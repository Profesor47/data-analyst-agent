"""The agent loop: the model proposes tool calls, the harness carries them out.

The loop is written by hand rather than with the SDK's tool runner because
the harness needs to swap the model for a scripted backend in tests, record
a trace of every step, enforce a step budget and stop on a structured
``final_answer`` call.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .backends import PRICES
from .datasets import load_tables
from .sandbox import Sandbox
from .tools import ToolBox, api_tools, validate_input

SYSTEM_PROMPT = """\
You are a data analyst. You answer questions about the tables you can reach with your tools, and every \
number you report must come from a computation you ran in this session.

Look at a table with describe_table before writing code against it, so that column names, units and the \
time span are right. Compute with run_python; if a cell fails, read the error and fix the cause. Before \
reporting, check the result against the question: the subset, the units, the formula it defines, and \
whether the period or variable it asks about exists in the data. If the tables cannot answer the question, \
say so and set value to null; do not fill the gap from outside knowledge.

Finish by calling final_answer once, with the headline number unrounded in value."""

REMINDER_AT = 2  # model turns left when the budget reminder is sent


@dataclass
class RunResult:
    question: str
    status: str            # answered | no_final_answer | step_limit | refused | truncated | api_error
    answer: str | None = None
    value: float | None = None
    method: str | None = None
    caveats: str | None = None
    steps: int = 0         # model calls
    tool_calls: int = 0
    tool_errors: int = 0
    figures: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    cost_usd: float | None = None
    seconds: float = 0.0
    model: str = ""
    trace: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("trace")
        return d


def _block_dict(b) -> dict:
    if hasattr(b, "model_dump"):
        d = b.model_dump(exclude_none=True)
        d.pop("signature", None)  # opaque; not useful in a human-readable trace
        return d
    return {k: v for k, v in asdict(b).items() if v is not None}


def _cost(model: str, usage: dict) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    return round((usage["input_tokens"] * p[0] + usage["output_tokens"] * p[1]
                  + usage["cache_creation_input_tokens"] * p[2] + usage["cache_read_input_tokens"] * p[3]) / 1e6, 4)


class Agent:
    def __init__(self, backend, sandbox: Sandbox, tables=None, max_steps: int = 12,
                 system_prompt: str = SYSTEM_PROMPT, budget_reminder: bool = True):
        self.backend = backend
        self.tools = ToolBox(sandbox, tables if tables is not None else load_tables())
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        # The reminder is a mid-conversation system message, which current Claude models accept;
        # turn it off for models that do not.
        self.budget_reminder = budget_reminder

    def run(self, question: str) -> RunResult:
        t0 = time.perf_counter()
        model = getattr(self.backend, "model", "unknown")
        res = RunResult(question=question, status="step_limit", model=model)
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0,
                 "cache_read_input_tokens": 0}
        messages: list[dict] = [{"role": "user", "content": question}]
        tools = api_tools()
        nudged = False

        def log(event: dict) -> None:
            res.trace.append({"t": round(time.perf_counter() - t0, 2), **event})

        for step in range(1, self.max_steps + 1):
            try:
                resp = self.backend.create(self.system_prompt, tools, messages)
            except Exception as e:  # BackendError and anything unexpected end the run, recorded
                res.status, res.answer = "api_error", str(e)
                log({"type": "error", "message": str(e)})
                break
            res.steps = step
            for k in usage:
                usage[k] += getattr(resp.usage, k, 0) or 0
            log({"type": "model", "step": step, "stop_reason": resp.stop_reason,
                 "blocks": [_block_dict(b) for b in resp.content]})
            # The assistant turn goes back unchanged, thinking blocks included.
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason == "refusal":
                res.status = "refused"
                details = getattr(resp, "stop_details", None)
                category = details.get("category") if isinstance(details, dict) else getattr(details, "category", None)
                res.answer = f"declined by the model (category: {category})"
                break
            if resp.stop_reason == "max_tokens":
                res.status = "truncated"
                break
            if resp.stop_reason == "pause_turn":
                continue

            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                said = " ".join(b.text for b in resp.content if b.type == "text" and b.text).strip()
                if nudged:
                    res.status, res.answer = "no_final_answer", said or None
                    break
                messages.append({"role": "user",
                                 "content": "Please submit your result with the final_answer tool."})
                nudged = True
                continue

            results, final = [], None
            for b in calls:
                out = self.tools(b.name, b.input)
                res.tool_calls += 1
                res.tool_errors += out.is_error
                res.figures.extend(out.figures)
                log({"type": "tool", "name": b.name, "input": b.input, "output": out.content,
                     "is_error": out.is_error})
                r = {"type": "tool_result", "tool_use_id": b.id, "content": out.content}
                if out.is_error:
                    r["is_error"] = True
                results.append(r)
                if b.name == "final_answer" and validate_input(b.name, b.input) is None:
                    final = b.input
            messages.append({"role": "user", "content": results})

            if final is not None:
                res.status = "answered"
                res.answer, res.method, res.caveats = final["answer"], final["method"], final["caveats"]
                res.value = None if final["value"] is None else float(final["value"])
                break
            left = self.max_steps - step
            if self.budget_reminder and left == REMINDER_AT:
                messages.append({"role": "system",
                                 "content": f"{left} model turns remain. Finish the analysis and call "
                                            f"final_answer within them."})

        res.usage = usage
        res.cost_usd = _cost(model, usage)
        res.seconds = round(time.perf_counter() - t0, 2)
        return res


def save_run(res: RunResult, out_dir: str | Path, name: str) -> Path:
    """Write the run as JSON (machine-readable) and Markdown (for reading)."""
    import json

    from .trace import to_markdown
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(asdict(res), indent=1, default=str), encoding="utf-8")
    md = out / f"{name}.md"
    md.write_text(to_markdown(res), encoding="utf-8")
    return md
