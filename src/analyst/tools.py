"""Tool definitions given to the model, and the code that carries them out."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from .datasets import TABLES
from .sandbox import Sandbox

TOOLS: list[dict] = [
    {
        "name": "list_tables",
        "description": "List the tables available for analysis, with their size and a one-line description. "
                       "Call this first if you do not know which table holds the data you need.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "describe_table",
        "description": "Show a table's columns, data types, missing-value counts, summary statistics and the "
                       "first rows. Use it before writing code against a table so that column names and units "
                       "are right.",
        "input_schema": {
            "type": "object",
            "properties": {"table": {"type": "string", "enum": sorted(TABLES),
                                     "description": "Name of the table."}},
            "required": ["table"], "additionalProperties": False,
        },
    },
    {
        "name": "run_python",
        "description": (
            "Run Python code in a persistent notebook-like session and return what it prints plus the value of "
            "the last expression. Variables persist between calls. Each table is already loaded as a pandas "
            "DataFrame with the table's name (macrodata, statecrime, fair, grunfeld). Pre-imported: pd, np, sm "
            "(statsmodels.api), smf (statsmodels.formula.api), stats (scipy.stats), plt (matplotlib.pyplot). "
            "To keep a chart, draw it with plt and call save_figure('short title'). File, network and process "
            "access are blocked and each call is limited to 30 seconds. Print only what you need; long output "
            "is truncated."),
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source to execute."}},
            "required": ["code"], "additionalProperties": False,
        },
    },
    {
        "name": "final_answer",
        "description": (
            "Submit the answer to the user's question and end the task. Call it exactly once, after you have "
            "computed the result. If the data cannot answer the question, say so in 'answer' and set 'value' to "
            "null rather than guessing."),
        "input_schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string",
                           "description": "Direct answer in one to three sentences, with the key number(s)."},
                "value": {"type": ["number", "null"],
                          "description": "The single headline number, unrounded, or null if there is none."},
                "method": {"type": "string",
                           "description": "One or two sentences on how the result was computed."},
                "caveats": {"type": "string",
                            "description": "Limitations of the data or method that matter for the answer; "
                                           "empty string if none."},
            },
            "required": ["answer", "value", "method", "caveats"], "additionalProperties": False,
        },
    },
]
TOOL_NAMES = {t["name"] for t in TOOLS}
_SCHEMAS = {t["name"]: t["input_schema"] for t in TOOLS}
_JSON_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "object": dict,
               "array": list, "null": type(None)}


def api_tools(strict: bool = True) -> list[dict]:
    """Tool list as sent to the API: strict schemas so tool inputs always validate."""
    return [{**t, "strict": True} if strict else dict(t) for t in TOOLS]


def validate_input(name: str, data: object) -> str | None:
    """Return an error message if ``data`` does not match the tool's schema, else None.

    Strict tool use already guarantees this for responses from the API; the
    check still runs because other backends (and future changes) might not.
    """
    if name not in _SCHEMAS:
        return f"unknown tool '{name}'"
    schema = _SCHEMAS[name]
    if not isinstance(data, dict):
        return "tool input must be a JSON object"
    props = schema["properties"]
    extra = set(data) - set(props)
    if extra:
        return f"unexpected field(s): {sorted(extra)}"
    missing = [k for k in schema["required"] if k not in data]
    if missing:
        return f"missing required field(s): {missing}"
    for k, v in data.items():
        types = props[k]["type"]
        types = types if isinstance(types, list) else [types]
        py: list[type] = []
        for t in types:
            py.extend(_JSON_TYPES[t] if isinstance(_JSON_TYPES[t], tuple) else [_JSON_TYPES[t]])
        if isinstance(v, bool) and "boolean" not in types:  # bool is a subclass of int in Python
            return f"field '{k}' must be of type {types}"
        if not isinstance(v, tuple(py)):
            return f"field '{k}' must be of type {types}"
        if "enum" in props[k] and v not in props[k]["enum"]:
            return f"field '{k}' must be one of {props[k]['enum']}"
    return None


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    figures: tuple[str, ...] = ()


class ToolBox:
    """Carries out tool calls against the tables and the sandbox."""

    def __init__(self, sandbox: Sandbox, tables: dict[str, pd.DataFrame]):
        self.sandbox = sandbox
        self.tables = tables

    def __call__(self, name: str, data: dict) -> ToolOutcome:
        err = validate_input(name, data)
        if err:
            return ToolOutcome(f"Invalid input for {name}: {err}", is_error=True)
        if name == "list_tables":
            return ToolOutcome(self._list())
        if name == "describe_table":
            return ToolOutcome(self._describe(data["table"]))
        if name == "run_python":
            r = self.sandbox.execute(data["code"])
            return ToolOutcome(r.as_tool_content(), is_error=not r.ok, figures=tuple(r.figures))
        if name == "final_answer":
            return ToolOutcome("Answer recorded.")
        return ToolOutcome(f"unknown tool '{name}'", is_error=True)

    def _list(self) -> str:
        rows = [{"table": n, "rows": len(self.tables[n]), "columns": self.tables[n].shape[1],
                 "grain": TABLES[n].grain, "description": TABLES[n].description} for n in TABLES]
        return json.dumps(rows, indent=1)

    def _describe(self, name: str) -> str:
        df = self.tables[name]
        info = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                             "unique": df.nunique()})
        num = df.select_dtypes("number")
        with pd.option_context("display.width", 140, "display.max_columns", 30):
            parts = [f"{name}: {len(df)} rows x {df.shape[1]} columns ({TABLES[name].grain})",
                     TABLES[name].description, "", "columns:", info.to_string(), "",
                     "summary statistics:", num.describe().T.round(3).to_string(), "",
                     "first rows:", df.head(5).to_string()]
        return "\n".join(parts)
