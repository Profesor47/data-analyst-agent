"""Run the evaluation set and write a scored report.

    python -m analyst.evaluate --backend anthropic          # the real agent (needs API access)
    python -m analyst.evaluate --backend oracle             # scripted replay, checks the harness offline

The oracle backend plays a perfect analyst: it inspects the table, runs the
reference computation through the same sandbox and tools, and submits the
result. It should score 100 %; anything less means the harness, the tools or
the grader is broken. It says nothing about any model.
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path

from .agent import Agent, save_run
from .backends import DEFAULT_MODEL, AnthropicBackend, ScriptedBackend, call, last_tool_output, text
from .datasets import load_tables
from .evalset import CASES, EvalCase, grade, ground_truth
from .sandbox import Sandbox


def oracle_script(case: EvalCase) -> list:
    if case.kind == "abstain":
        return [[call("describe_table", table=case.table)],
                [text("The table does not contain this information."),
                 call("final_answer", answer="The table does not contain the data needed to answer this.",
                      value=None, method="Checked the table's columns and time span.", caveats="")]]

    def submit(messages):
        out = last_tool_output(messages)
        r = ast.literal_eval(out.strip().splitlines()[-1])
        if isinstance(r, str):
            return [call("final_answer", answer=f"The answer is {r}.", value=None,
                         method="Reference computation.", caveats="")]
        mention = " ".join(ast.literal_eval(out.strip().splitlines()[-2])) if "mention" in case.reference else ""
        return [call("final_answer", answer=f"The result is {r} {mention}".strip(), value=float(r),
                     method="Reference computation.", caveats="")]

    show = "print(mention)\n" if "mention" in case.reference else ""
    code = case.reference + "\n" + show + "result if isinstance(result, str) else float(result)"
    return [[call("describe_table", table=case.table)], [call("run_python", code=code)], submit]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["anthropic", "oracle"], default="anthropic")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="high")
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--only", nargs="*", help="case ids to run")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = Path(a.out or f"evals/{a.backend}")
    cases = [c for c in CASES if not a.only or c.id in a.only]
    tables = load_tables()
    rows = []
    t0 = time.time()
    with Sandbox(figure_dir=out / "figures") as sb:
        for case in cases:
            backend = (ScriptedBackend(oracle_script(case)) if a.backend == "oracle"
                       else AnthropicBackend(model=a.model, effort=a.effort))
            # a fresh worker per question, so that no state leaks from one case to the next
            sb.close()
            sb.start()
            agent = Agent(backend, sb, tables=tables, max_steps=a.max_steps)
            res = agent.run(case.question)
            truth = ground_truth(case, tables)
            g = grade(case, truth, res.status, res.answer, res.value)
            save_run(res, out / "traces", case.id)
            rows.append({"id": case.id, "kind": case.kind, "tags": list(case.tags), **g,
                         "expected": truth["result"], "value": res.value, "status": res.status,
                         "turns": res.steps, "tool_calls": res.tool_calls, "tool_errors": res.tool_errors,
                         "seconds": res.seconds, "cost_usd": res.cost_usd, **res.usage})
            print(f"{case.id:24s} {'PASS' if g['correct'] else 'FAIL'}  {g['reason']}")
    n = len(rows)
    summary = {
        "backend": a.backend, "model": a.model if a.backend == "anthropic" else "oracle",
        "effort": a.effort if a.backend == "anthropic" else None, "cases": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "mean_turns": sum(r["turns"] for r in rows) / n,
        "tool_error_rate": sum(r["tool_errors"] for r in rows) / max(1, sum(r["tool_calls"] for r in rows)),
        "total_cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 4),
        "wall_minutes": round((time.time() - t0) / 60, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"summary": summary, "cases": rows}, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    if a.backend == "oracle" and summary["accuracy"] < 1.0:
        raise SystemExit("oracle replay should score 100 %: the harness, tools or grader is broken")


if __name__ == "__main__":
    main()
