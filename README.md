<h1 align="center">Data Analyst Agent</h1>

<p align="center">
  <b>A tool-using LLM agent that answers questions about tabular data by writing and running pandas code in a sandbox, with traces, guardrails and an evaluation set whose ground truth is computed from the data</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="Claude API" src="https://img.shields.io/badge/Claude%20API-tool%20use-d97757">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-statsmodels-150458?logo=pandas&logoColor=white">
  <img alt="tests" src="https://github.com/Profesor47/data-analyst-agent/actions/workflows/tests.yml/badge.svg">
</p>

---

Ask a question in plain English, such as *"Estimate Okun's law from the macro data: what is the slope?"*. The agent then looks at the tables, writes Python, reads the output, fixes its own errors and submits a structured answer that states the number, the method and the caveats. Every step is recorded, so a reviewer can check how each number was produced. The model is Claude Opus 5.5, reached through the Anthropic Messages API, and the loop that drives it is written by hand in [`agent.py`](src/analyst/agent.py).

```mermaid
flowchart LR
    Q[Question] --> L{Agent loop}
    L -- messages + tools --> M[Claude Opus 5.5]
    M -- tool calls --> L
    L --> T1[list_tables / describe_table]
    L --> T2[run_python]
    T2 --> P[Policy check<br/>AST walk]
    P --> W[Worker process<br/>persistent state, 30 s limit]
    L -- final_answer --> R[Answer + value + method + caveats]
    L --> TR[(Trace<br/>JSON + Markdown)]
```

## Tools

| Tool | What it does |
|---|---|
| `list_tables` | Names, sizes and descriptions of the four tables |
| `describe_table` | Column types, missing values, summary statistics and the first rows |
| `run_python` | Runs code in a notebook-like session; tables are pre-loaded as DataFrames, and pandas, NumPy, SciPy, statsmodels and matplotlib are available |
| `final_answer` | Ends the task with `answer`, `value` (a number or null), `method` and `caveats` |

All four schemas are declared with `strict: true`, so the arguments returned by the API always match the schema. The harness validates them again ([`tools.py`](src/analyst/tools.py)), because the scripted backend used in the tests offers no such guarantee.

The tables (US macroeconomic series 1959-2009, US state crime 2009, the Fair affairs survey and the Grunfeld investment panel) ship with statsmodels, so nothing has to be downloaded.

## Guardrails

Code written by the model runs in a separate worker process ([`sandbox.py`](src/analyst/sandbox.py)). Before a cell is sent there, an AST walk rejects imports outside an allow-list, calls such as `open`, `eval` and `__import__`, dunder attribute access, and pandas or NumPy methods that read or write files. Inside the worker, the builtins are replaced by a reduced set whose `__import__` enforces the same allow-list. A cell that runs longer than 30 seconds is stopped by killing the worker; a new one is started, and the model is told that its variables are gone. Long output is truncated before it reaches the model, which keeps one careless `print(df)` from filling the context window.

These checks stop accidental damage and obvious misuse. They are not a security boundary against deliberately hostile code, and a deployment that accepts questions from untrusted users should run the worker in a container or a virtual machine.

## The agent loop

The loop follows the Messages API tool-use protocol and adds the controls an evaluation needs:

- Each assistant turn is appended to the history unchanged, thinking blocks included, and all tool results of a turn go back in one user message, as the API expects for parallel tool calls.
- A failed cell returns its error with `is_error: true`, and the model is expected to fix the cause. The test suite checks this recovery path with a deliberate typo in a column name.
- Two turns before the step budget runs out, a mid-conversation system message asks the model to finish. If the model stops without calling `final_answer`, it is asked once to do so.
- The stop reasons `refusal` and `max_tokens` end the run with an explicit status, and API errors are recorded in the trace without crashing the evaluation.
- Automatic prompt caching is enabled, so each turn reads the conversation so far from the cache. Server-side fallbacks are requested so that a safety-classifier decline is retried on another model within the same call.

Every run produces a JSON record and a Markdown transcript ([`trace.py`](src/analyst/trace.py)) with each tool call, its output, token counts and an estimated cost.

## Evaluation

[`evalset.py`](src/analyst/evalset.py) holds 14 questions across the four tables. Each question fixes its own definitions, for example *"400 times the quarter-on-quarter change in log realgdp"*, so a correct analysis has exactly one answer. The expected values are produced by reference code run on the same tables; none of them is typed by hand.

| Category | Cases | Example |
|---|---|---|
| Lookup and filtering | 4 | Which state, excluding DC, has the highest violent crime rate? |
| Statistics and aggregation | 4 | Correlation between poverty and violent crime across the 51 rows |
| Derived variables and multi-step work | 2 | Which decade had the highest average CPI inflation? |
| Model fitting | 2 | Odds ratio for `rate_marriage` in a six-variable logistic regression |
| Unanswerable | 2 | Unemployment in 2015 (the data end in 2009); median income (no such column) |

Numeric answers are graded with an absolute or relative tolerance, and named answers by whether the right name appears. For the two unanswerable questions, the agent passes only if it returns no value, so a confident guess counts as a failure.

### Checking the harness without a model

The evaluation can be replayed with an **oracle** backend that behaves like a perfect analyst. It runs the reference computation through the same tools and sandbox, then submits the result. This checks the plumbing (tools, sandbox, trace, grader) independently of any model, and it scores 14 out of 14. Because it says nothing about model quality, it runs in CI on every push, together with 31 unit tests that use scripted model turns and make no API calls.

```bash
PYTHONPATH=src pytest -q tests                                        # 31 tests, offline
PYTHONPATH=src python -m analyst.evaluate --backend oracle            # 14/14 expected
```

### Running the real agent

The live evaluation calls the API and is billed, so it is not part of CI, and this repository does not yet include its results. To run it, sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`), then:

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m analyst.evaluate --backend anthropic --effort high   # writes evals/anthropic/
PYTHONPATH=src python -m analyst "Which firm in the Grunfeld data invested most relative to its capital stock?"
```

The report in `evals/anthropic/results.json` gives accuracy, model turns, the tool-error rate and the cost per question, and `evals/anthropic/traces/` holds a transcript for each case.

## Design notes

**Why a hand-written loop.** The SDK's tool runner would drive the same loop with less code. Writing it by hand lets the model be swapped for a scripted backend in tests, and lets the harness enforce the step budget, stop on `final_answer` and record a trace of every step. A hosted alternative is Anthropic's Managed Agents, which runs the loop and a sandbox on Anthropic's side; it was not used here because the purpose of the project is to show the harness itself.

**Why a structured final answer.** A free-text reply would have to be parsed to grade it. With `final_answer`, the headline number arrives as a typed field, and the `caveats` field gives the model a place to state limitations, such as an affairs measure that is not a count.

## Layout

```text
src/analyst/
  agent.py      the loop, budgets, stop-reason handling, run records
  backends.py   Claude API backend and the scripted backend
  tools.py      tool schemas, input validation, tool execution
  sandbox.py    policy check and the persistent worker process
  datasets.py   the four bundled tables and their descriptions
  evalset.py    14 questions, reference code, grader
  evaluate.py   evaluation runner (anthropic or oracle backend)
  trace.py      Markdown transcripts
tests/          31 tests: sandbox policy, timeouts, recovery, budgets, grading
evals/oracle/   oracle replay results and transcripts
```

## Limitations

Fourteen questions are enough to catch a broken harness and to compare settings such as effort levels, but too few to estimate accuracy precisely: one question changes the score by seven percentage points. The questions were written by the author of the harness, and an independent set would be a stronger test. The sandbox, as noted above, is a guardrail and not an isolation boundary.
