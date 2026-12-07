"""Tests for the harness. No test calls the API: the model is replaced by a
scripted backend, so the suite runs offline and in CI."""

import pytest

from analyst.agent import Agent
from analyst.backends import Reply, ScriptedBackend, call, text
from analyst.datasets import load_tables
from analyst.evalset import CASES, grade, ground_truth
from analyst.sandbox import PolicyViolation, Sandbox, check_policy
from analyst.tools import TOOLS, validate_input


@pytest.fixture(scope="module")
def tables():
    return load_tables()


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    with Sandbox(figure_dir=tmp_path_factory.mktemp("figs"), timeout=8) as sb:
        yield sb


# ---------------------------------------------------------------- sandbox policy

@pytest.mark.parametrize("code", [
    "import os",
    "from subprocess import run",
    "open('secrets.txt').read()",
    "statecrime.to_csv('out.csv')",
    "pd.read_csv('http://example.com/x.csv')",
    "().__class__.__base__",
    "pd.io.common.os.getcwd()",
    "eval('1+1')",
    "__builtins__",
])
def test_policy_blocks(code):
    with pytest.raises(PolicyViolation):
        check_policy(code)


@pytest.mark.parametrize("code", [
    "import numpy as np\nnp.mean([1, 2])",
    "from scipy import stats\nstats.pearsonr([1, 2, 3], [1, 2, 4])",
    "x = [3, 1, 2]\nx.remove(1)\nsorted(x)",
    "statecrime.sort_values('violent').head()",
])
def test_policy_allows_ordinary_analysis(code):
    check_policy(code)


def test_sandbox_returns_last_expression_and_keeps_state(sandbox):
    r = sandbox.execute("a = statecrime.violent.max()\nprint('rows', len(statecrime))\na * 2")
    assert r.ok and "rows 51" in r.output
    r2 = sandbox.execute("a / 2")
    assert r2.ok, r2.error


def test_sandbox_reports_errors_with_line(sandbox):
    r = sandbox.execute("x = 1\ny = macrodata['no_such_column']")
    assert not r.ok and "KeyError" in r.error and "line 2" in r.error


def test_sandbox_blocks_runtime_import(sandbox):
    r = sandbox.execute("m = 'o' + 's'\n__import__(m)")
    assert not r.ok  # caught by the static policy
    r = sandbox.execute("import importlib")
    assert not r.ok and "not allowed" in r.error


def test_sandbox_timeout_restarts_worker(sandbox):
    sandbox.execute("kept = 1")
    r = sandbox.execute("while True:\n    pass")
    assert not r.ok and r.reset and "timed out" in r.error
    after = sandbox.execute("kept")
    assert not after.ok and "NameError" in after.error   # state is gone, as the model is told
    assert sandbox.execute("len(fair)").output == "6366"  # tables are back


def test_sandbox_saves_figures(sandbox):
    r = sandbox.execute("plt.plot([1, 2, 3])\nsave_figure('Test plot')")
    assert r.ok and r.figures and r.figures[0].endswith("test_plot.png")
    assert (sandbox.figure_dir / r.figures[0]).exists()


def test_long_output_is_truncated(sandbox):
    r = sandbox.execute("print('x' * 50000)")
    assert len(r.as_tool_content()) < 7000 and "omitted" in r.as_tool_content()


# ---------------------------------------------------------------- tool schemas

def test_tool_schemas_are_strict_compatible():
    for t in TOOLS:
        s = t["input_schema"]
        assert s["additionalProperties"] is False
        assert set(s["required"]) == set(s["properties"]), t["name"]


def test_validate_input():
    ok = {"answer": "a", "value": 1.5, "method": "m", "caveats": ""}
    assert validate_input("final_answer", ok) is None
    assert validate_input("final_answer", {**ok, "value": None}) is None
    assert "missing" in validate_input("final_answer", {"answer": "a"})
    assert "unexpected" in validate_input("final_answer", {**ok, "extra": 1})
    assert validate_input("final_answer", {**ok, "value": "12"}) is not None
    assert validate_input("final_answer", {**ok, "value": True}) is not None
    assert validate_input("describe_table", {"table": "nope"}) is not None


# ---------------------------------------------------------------- agent loop

def test_agent_recovers_from_a_tool_error(sandbox, tables):
    backend = ScriptedBackend([
        [call("run_python", code="statecrime['violnt'].max()")],          # typo -> KeyError
        [text("Fixing the column name."), call("run_python", code="statecrime['violent'].max()")],
        [call("final_answer", answer="1348.9", value=1348.9, method="max", caveats="")],
    ])
    res = Agent(backend, sandbox, tables=tables).run("max violent rate?")
    assert res.status == "answered" and res.value == pytest.approx(1348.9)
    assert res.tool_calls == 3 and res.tool_errors == 1
    # the error went back to the model flagged as an error
    first_results = backend.requests[1][-1]["content"]
    assert first_results[0]["is_error"] is True and "KeyError" in first_results[0]["content"]


def test_parallel_tool_calls_share_one_result_message(sandbox, tables):
    backend = ScriptedBackend([
        [call("describe_table", table="fair"), call("describe_table", table="grunfeld")],
        [call("final_answer", answer="done", value=None, method="-", caveats="")],
    ])
    Agent(backend, sandbox, tables=tables).run("q")
    msg = backend.requests[1][-1]
    assert msg["role"] == "user" and len(msg["content"]) == 2
    assert {b["tool_use_id"] for b in msg["content"]} == {b.id for b in backend.requests[1][-2]["content"]}


def test_invalid_final_answer_is_rejected_and_loop_continues(sandbox, tables):
    backend = ScriptedBackend([
        [call("final_answer", answer="x")],
        [call("final_answer", answer="x", value=2.0, method="m", caveats="")],
    ])
    res = Agent(backend, sandbox, tables=tables).run("q")
    assert res.status == "answered" and res.steps == 2 and res.tool_errors == 1


def test_nudge_then_give_up_without_final_answer(sandbox, tables):
    backend = ScriptedBackend([[text("The answer is 3.")], [text("Still 3.")]])
    res = Agent(backend, sandbox, tables=tables).run("q")
    assert res.status == "no_final_answer" and res.answer == "Still 3."
    assert "final_answer" in backend.requests[1][-1]["content"]


def test_step_limit_and_budget_reminder(sandbox, tables):
    backend = ScriptedBackend([[call("list_tables")] for _ in range(5)])
    res = Agent(backend, sandbox, tables=tables, max_steps=4).run("q")
    assert res.status == "step_limit" and res.steps == 4
    reminders = [m for m in backend.requests[-1] if m["role"] == "system"]
    assert len(reminders) == 1 and "2 model turns remain" in reminders[0]["content"]


def test_refusal_and_truncation_stop_the_run(sandbox, tables):
    refusal = Reply([], "refusal", stop_details={"category": "cyber"})
    res = Agent(ScriptedBackend([refusal]), sandbox, tables=tables).run("q")
    assert res.status == "refused" and "cyber" in res.answer
    res = Agent(ScriptedBackend([Reply([text("...")], "max_tokens")]), sandbox, tables=tables).run("q")
    assert res.status == "truncated"


def test_backend_failure_is_recorded(sandbox, tables):
    class Broken:
        model = "broken"

        def create(self, *a):
            raise RuntimeError("network down")

    res = Agent(Broken(), sandbox, tables=tables).run("q")
    assert res.status == "api_error" and "network down" in res.answer


# ---------------------------------------------------------------- grading

def test_ground_truth_and_grader(tables):
    case = next(c for c in CASES if c.id == "crime_poverty_corr")
    truth = ground_truth(case, tables)
    assert -1 < truth["result"] < 1
    assert grade(case, truth, "answered", "r", truth["result"] + 0.001)["correct"]
    assert not grade(case, truth, "answered", "r", truth["result"] + 0.01)["correct"]
    assert not grade(case, truth, "step_limit", None, truth["result"])["correct"]


def test_abstention_cases_have_no_answer_in_the_data(tables):
    assert tables["macrodata"].year.max() < 2015
    assert not any("income" in c for c in tables["statecrime"].columns)
    abstain = next(c for c in CASES if c.kind == "abstain")
    truth = ground_truth(abstain, tables)
    assert grade(abstain, truth, "answered", "not in the data", None)["correct"]
    assert not grade(abstain, truth, "answered", "about 5 %", 5.0)["correct"]


def test_text_cases_require_the_name(tables):
    case = next(c for c in CASES if c.id == "grunfeld_top_firm")
    truth = ground_truth(case, tables)
    assert truth["result"] == "General Motors"
    assert grade(case, truth, "answered", "It was General Motors.", None)["correct"]
    assert not grade(case, truth, "answered", "It was IBM.", None)["correct"]
