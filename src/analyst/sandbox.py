"""Execution of model-written Python in a separate, persistent worker process.

Each call is first checked against a static policy (an AST walk), then sent
to a child process that holds the session state, so variables defined in one
call are visible in the next, like a notebook. A call that runs longer than
the time limit is stopped by killing the worker; a fresh one is started and
the model is told that its state was lost.

These measures stop accidents and obvious misuse (reading files, shelling
out, network access through imports, runaway loops). They are not a security
boundary against deliberately hostile code; run untrusted workloads in a
container or virtual machine.
"""

from __future__ import annotations

import ast
import contextlib
import io
import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_IMPORTS = {
    "math", "statistics", "itertools", "collections", "functools", "datetime", "re", "json",
    "numpy", "pandas", "scipy", "statsmodels", "matplotlib",
}
BLOCKED_CALLS = {
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "exit", "quit", "help", "memoryview",
}
# writers, readers and process helpers reachable as attributes of allowed modules
BLOCKED_ATTRS = {
    "to_csv", "to_excel", "to_pickle", "to_parquet", "to_json", "to_sql", "to_hdf", "to_feather",
    "to_stata", "to_latex", "to_clipboard", "to_orc", "to_xml", "savefig", "save", "savez", "tofile",
    "read_csv", "read_excel", "read_pickle", "read_parquet", "read_json", "read_sql", "read_html",
    "read_table", "read_fwf", "read_hdf", "read_feather", "read_xml", "read_clipboard", "load", "fromfile",
    "system", "popen", "spawn", "fork", "rmdir", "unlink",
    # modules re-exported as attributes of allowed packages (e.g. pd.io.common.os)
    "os", "sys", "subprocess", "shutil", "socket", "builtins", "importlib", "pathlib", "ctypes",
}
MAX_OUTPUT_CHARS = 6000


class PolicyViolation(ValueError):
    pass


def check_policy(code: str) -> None:
    """Raise PolicyViolation if the code uses a construct outside the policy."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise PolicyViolation(f"SyntaxError: {e.msg} (line {e.lineno})") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise PolicyViolation(f"import of '{a.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                raise PolicyViolation(f"import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            raise PolicyViolation(f"call to '{node.func.id}()' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise PolicyViolation(f"access to dunder attribute '{node.attr}' is not allowed")
            if node.attr in BLOCKED_ATTRS:
                raise PolicyViolation(f"'.{node.attr}' is not allowed (no file or process access; "
                                      f"use save_figure() for charts)")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            raise PolicyViolation(f"name '{node.id}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            raise PolicyViolation("global/nonlocal statements are not allowed")


def _truncate(s: str, n: int = MAX_OUTPUT_CHARS) -> str:
    return s if len(s) <= n else s[: n // 2] + f"\n... [{len(s) - n} characters omitted] ...\n" + s[-n // 2:]


# ----------------------------------------------------------------------------- worker side

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of '{name}' is not allowed")
    return __import__(name, globals, locals, fromlist, level)


def _namespace(figure_dir: Path) -> dict:
    import builtins

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy.stats as stats
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    from .datasets import load_tables

    safe_builtins = {k: getattr(builtins, k) for k in dir(builtins)
                     if not k.startswith("_") and k not in BLOCKED_CALLS}
    safe_builtins["__import__"] = _safe_import
    saved: list[str] = []

    def save_figure(title: str) -> str:
        """Save the current matplotlib figure and return its file name."""
        figure_dir.mkdir(parents=True, exist_ok=True)
        slug = "".join(c if c.isalnum() else "_" for c in title.lower()).strip("_")[:40] or "figure"
        path = figure_dir / f"{len(saved) + 1:02d}_{slug}.png"
        fig = plt.gcf()
        if fig.axes and not fig.axes[0].get_title():
            fig.axes[0].set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        saved.append(path.name)
        return path.name

    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_rows", 40)
    ns = {"__builtins__": safe_builtins, "pd": pd, "np": np, "sm": sm, "smf": smf, "stats": stats,
          "plt": plt, "save_figure": save_figure, "_saved_figures": saved}
    ns.update(load_tables())
    return ns


def _run(code: str, ns: dict) -> dict:
    """Execute like a notebook cell: statements, then show the value of a final expression."""
    out = io.StringIO()
    n_figs = len(ns["_saved_figures"])
    value = None
    try:
        tree = ast.parse(code)
        last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        body = ast.Module(body=tree.body[:-1] if last else tree.body, type_ignores=[])
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            exec(compile(body, "<cell>", "exec"), ns)
            if last is not None:
                v = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns)
                if v is not None:
                    value = repr(v)
        ok, err = True, None
    except Exception as e:  # noqa: BLE001 - every error goes back to the model
        tb = traceback.extract_tb(e.__traceback__)
        line = next((f.lineno for f in reversed(tb) if f.filename == "<cell>"), None)
        ok, err = False, f"{type(e).__name__}: {e}" + (f" (line {line})" if line else "")
    return {"ok": ok, "stdout": out.getvalue(), "value": value, "error": err,
            "figures": ns["_saved_figures"][n_figs:]}


def _worker(conn, figure_dir: str) -> None:
    ns = _namespace(Path(figure_dir))
    conn.send({"ready": True})
    while True:
        msg = conn.recv()
        if msg is None:
            break
        conn.send(_run(msg, ns))


# ----------------------------------------------------------------------------- parent side

@dataclass
class ExecResult:
    ok: bool
    output: str
    error: str | None = None
    figures: list[str] = field(default_factory=list)
    seconds: float = 0.0
    reset: bool = False

    def as_tool_content(self) -> str:
        parts = []
        if self.output:
            parts.append(self.output)
        if self.figures:
            parts.append("saved figures: " + ", ".join(self.figures))
        if self.error:
            parts.append(f"ERROR: {self.error}")
        if self.reset:
            parts.append("NOTE: the sandbox was restarted; variables you defined earlier are gone "
                         "(the tables are loaded again).")
        return _truncate("\n".join(parts) or "(no output; end the cell with an expression to see a value)")


class Sandbox:
    def __init__(self, figure_dir: str | Path = "figures", timeout: float = 30.0, start_timeout: float = 120.0):
        self.figure_dir = Path(figure_dir)
        self.timeout = timeout
        self.start_timeout = start_timeout
        self._proc = None
        self._conn = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self) -> None:
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child, str(self.figure_dir)), daemon=True)
        self._proc.start()
        if not self._conn.poll(self.start_timeout):
            self.close()
            raise RuntimeError("sandbox worker did not start")
        self._conn.recv()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.is_alive():
                    self._conn.send(None)
                    self._proc.join(2)
            except (BrokenPipeError, OSError):
                pass
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join()
        self._proc = self._conn = None

    def _restart(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            self._proc.kill()
            self._proc.join()
        self._proc = None
        self.start()

    def execute(self, code: str) -> ExecResult:
        t0 = time.perf_counter()
        try:
            check_policy(code)
        except PolicyViolation as e:
            return ExecResult(False, "", f"blocked by sandbox policy: {e}")
        if self._proc is None or not self._proc.is_alive():
            self.start()
        self._conn.send(code)
        if not self._conn.poll(self.timeout):
            self._restart()
            return ExecResult(False, "", f"timed out after {self.timeout:.0f} s", reset=True,
                              seconds=time.perf_counter() - t0)
        r = self._conn.recv()
        out = r["stdout"]
        if r["value"] is not None:
            out = (out + ("\n" if out and not out.endswith("\n") else "") + r["value"]) if out else r["value"]
        return ExecResult(r["ok"], out.rstrip(), r["error"], r["figures"], time.perf_counter() - t0)
