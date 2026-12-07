"""Render a run's trace as Markdown, so that every step can be audited."""

from __future__ import annotations


def _clip(s: str, n: int = 1500) -> str:
    return s if len(s) <= n else s[:n] + f"\n... ({len(s) - n} more characters)"


def to_markdown(res) -> str:
    lines = [f"# {res.question}", "",
             f"**Status:** {res.status} | **model:** `{res.model}` | **model turns:** {res.steps} | "
             f"**tool calls:** {res.tool_calls} ({res.tool_errors} errors) | **time:** {res.seconds} s"
             + (f" | **cost:** ${res.cost_usd:.4f}" if res.cost_usd is not None else ""), ""]
    for ev in res.trace:
        if ev["type"] == "model":
            for b in ev["blocks"]:
                if b.get("type") == "text" and b.get("text"):
                    lines += [f"**Assistant (turn {ev['step']}):** {b['text'].strip()}", ""]
                elif b.get("type") == "thinking" and b.get("thinking"):
                    lines += [f"<details><summary>Reasoning summary (turn {ev['step']})</summary>", "",
                              b["thinking"].strip(), "", "</details>", ""]
        elif ev["type"] == "tool":
            name, inp = ev["name"], ev["input"]
            flag = " (error)" if ev["is_error"] else ""
            if name == "run_python":
                lines += [f"**Tool `run_python`**{flag}", "", "```python", inp.get("code", "").strip(), "```"]
            elif name == "final_answer":
                continue
            else:
                args = ", ".join(f"{k}={v!r}" for k, v in inp.items())
                lines += [f"**Tool `{name}({args})`**{flag}"]
            lines += ["", "```text", _clip(ev["output"]), "```", ""]
        elif ev["type"] == "error":
            lines += [f"**Error:** {ev['message']}", ""]
    if res.status == "answered":
        lines += ["## Final answer", "", res.answer or "", "",
                  f"- **value:** {res.value}", f"- **method:** {res.method}",
                  f"- **caveats:** {res.caveats or 'none stated'}"]
        if res.figures:
            lines += [f"- **figures:** {', '.join(res.figures)}"]
    elif res.answer:
        lines += ["## Outcome", "", res.answer]
    u = res.usage or {}
    if any(u.values()):
        lines += ["", f"Tokens: {u.get('input_tokens', 0)} input, {u.get('output_tokens', 0)} output, "
                      f"{u.get('cache_read_input_tokens', 0)} read from cache, "
                      f"{u.get('cache_creation_input_tokens', 0)} written to cache."]
    return "\n".join(lines) + "\n"
