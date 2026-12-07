"""Ask the agent a question from the command line.

    python -m analyst "Which state has the highest murder rate, and how does it compare with the median?"
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .agent import Agent, save_run
from .backends import DEFAULT_MODEL, AnthropicBackend
from .sandbox import Sandbox


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m analyst")
    p.add_argument("question")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-steps", type=int, default=12)
    p.add_argument("--out", default="runs")
    a = p.parse_args()
    name = re.sub(r"[^a-z0-9]+", "_", a.question.lower()).strip("_")[:50]
    out = Path(a.out)
    with Sandbox(figure_dir=out / "figures") as sb:
        res = Agent(AnthropicBackend(model=a.model, effort=a.effort), sb, max_steps=a.max_steps).run(a.question)
    md = save_run(res, out, name)
    print(f"[{res.status}] {res.answer}")
    if res.method:
        print(f"method: {res.method}")
    if res.caveats:
        print(f"caveats: {res.caveats}")
    print(f"{res.steps} model turns, {res.tool_calls} tool calls, {res.seconds} s"
          + (f", ${res.cost_usd:.4f}" if res.cost_usd is not None else "") + f"\ntrace: {md}")


if __name__ == "__main__":
    main()
