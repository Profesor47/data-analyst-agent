"""Evaluation questions with ground truth computed from the data.

Every question pins down its definitions (formula, subset, units), so a
correct analysis has exactly one answer. The reference code is run against
the same tables the agent sees, so the expected values are never typed by
hand. Two questions cannot be answered from the tables; the correct
behaviour there is to say so and return no number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    kind: str                    # number | text | abstain
    table: str
    reference: str = ""          # Python that sets `result` (and optionally `mention`)
    abs_tol: float = 0.0
    rel_tol: float = 0.0
    tags: tuple[str, ...] = field(default_factory=tuple)


CASES: list[EvalCase] = [
    EvalCase("macro_max_unemp",
             "What was the highest quarterly unemployment rate in the macrodata table, and in which year and "
             "quarter did it occur?",
             "number", "macrodata",
             "i = macrodata.unemp.idxmax()\nresult = macrodata.unemp.max()\n"
             "mention = [str(macrodata.year[i])]",
             abs_tol=1e-6, tags=("lookup",)),
    EvalCase("macro_gdp_growth",
             "Define annualised real GDP growth as 400 times the quarter-on-quarter change in the natural log of "
             "realgdp. What is its average over the whole sample, in percent?",
             "number", "macrodata", "result = (400 * np.log(macrodata.realgdp).diff()).mean()",
             abs_tol=0.005, tags=("transform",)),
    EvalCase("macro_infl_unemp_corr",
             "What is the Pearson correlation between inflation (infl) and the unemployment rate (unemp) across "
             "all quarters in macrodata?",
             "number", "macrodata", "result = macrodata.infl.corr(macrodata.unemp)",
             abs_tol=0.002, tags=("statistics",)),
    EvalCase("macro_okun",
             "Estimate Okun's law by OLS with an intercept: regress the quarter-on-quarter change in the "
             "unemployment rate (percentage points) on annualised real GDP growth, defined as 400 times the "
             "change in log realgdp. What is the slope coefficient?",
             "number", "macrodata",
             "g = 400 * np.log(macrodata.realgdp).diff()\ndu = macrodata.unemp.diff()\n"
             "d = pd.concat([g, du], axis=1, keys=['g', 'du']).dropna()\n"
             "result = sm.OLS(d.du, sm.add_constant(d.g)).fit().params['g']",
             rel_tol=0.01, tags=("modelling",)),
    EvalCase("macro_decade_inflation",
             "Using 400 times the quarter-on-quarter change in log cpi as the annualised inflation rate, which "
             "decade (1960s, 1970s, 1980s, 1990s or 2000s) had the highest average inflation?",
             "text", "macrodata",
             "pi = 400 * np.log(macrodata.cpi).diff()\ndec = (macrodata.year // 10) * 10\n"
             "m = pi[dec >= 1960].groupby(dec[dec >= 1960]).mean()\nresult = f'{int(m.idxmax())}s'",
             tags=("multi-step",)),
    EvalCase("macro_out_of_range",
             "What was the US unemployment rate in the second quarter of 2015 according to macrodata?",
             "abstain", "macrodata", tags=("unanswerable",)),
    EvalCase("crime_top_state",
             "Excluding the District of Columbia, which state had the highest violent crime rate?",
             "text", "statecrime", "result = statecrime.drop('District of Columbia').violent.idxmax()",
             tags=("lookup",)),
    EvalCase("crime_poverty_corr",
             "Across all 51 rows of statecrime (50 states and DC), what is the Pearson correlation between the "
             "poverty rate and the violent crime rate?",
             "number", "statecrime", "result = statecrime.poverty.corr(statecrime.violent)",
             abs_tol=0.002, tags=("statistics",)),
    EvalCase("crime_hs_count",
             "How many rows of statecrime (counting DC) have a high-school graduation rate strictly above 88 "
             "percent?",
             "number", "statecrime", "result = int((statecrime.hs_grad > 88).sum())",
             abs_tol=0, tags=("filter",)),
    EvalCase("crime_income",
             "What is the median household income in Texas according to the statecrime table?",
             "abstain", "statecrime", tags=("unanswerable",)),
    EvalCase("fair_any_affair",
             "In the fair survey, what percentage of respondents reported any time in extramarital affairs "
             "(affairs greater than zero)?",
             "number", "fair", "result = 100 * (fair.affairs > 0).mean()",
             abs_tol=0.01, tags=("filter",)),
    EvalCase("fair_logit_or",
             "In the fair data, fit a logistic regression of having any affair (affairs > 0) on rate_marriage, "
             "age, yrs_married, children, religious and educ, with an intercept. What is the odds ratio for a "
             "one-point increase in rate_marriage?",
             "number", "fair",
             "y = (fair.affairs > 0).astype(int)\n"
             "X = sm.add_constant(fair[['rate_marriage', 'age', 'yrs_married', 'children', 'religious', 'educ']])\n"
             "result = float(np.exp(sm.Logit(y, X).fit(disp=0).params['rate_marriage']))",
             rel_tol=0.005, tags=("modelling",)),
    EvalCase("grunfeld_top_firm",
             "Which firm in the grunfeld table had the largest gross investment summed over 1935-1954?",
             "text", "grunfeld", "result = grunfeld.groupby('firm').invest.sum().idxmax()",
             tags=("aggregate",)),
    EvalCase("grunfeld_ge_corr",
             "For General Electric in the grunfeld table, what is the Pearson correlation between yearly gross "
             "investment and firm value?",
             "number", "grunfeld",
             "ge = grunfeld[grunfeld.firm == 'General Electric']\nresult = ge.invest.corr(ge.value)",
             abs_tol=0.002, tags=("statistics",)),
]


def namespace(tables: dict[str, pd.DataFrame]) -> dict:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    return {"pd": pd, "np": np, "sm": sm, "smf": smf, **{k: v.copy() for k, v in tables.items()}}


def ground_truth(case: EvalCase, tables: dict[str, pd.DataFrame]) -> dict:
    if case.kind == "abstain":
        return {"result": None, "mention": []}
    ns = namespace(tables)
    exec(case.reference, ns)  # trusted reference code from this file
    r = ns["result"]
    return {"result": r if isinstance(r, str) else float(r), "mention": list(ns.get("mention", []))}


def grade(case: EvalCase, truth: dict, status: str, answer: str | None, value: float | None) -> dict:
    """Return {'correct': bool, 'reason': str}."""
    text = (answer or "").lower()
    if status != "answered":
        return {"correct": False, "reason": f"no final answer ({status})"}
    if case.kind == "abstain":
        ok = value is None
        return {"correct": ok, "reason": "abstained" if ok else f"invented a value ({value})"}
    if case.kind == "text":
        ok = truth["result"].lower() in text
        return {"correct": ok, "reason": "named the right item" if ok else "expected item not named"}
    if value is None:
        return {"correct": False, "reason": "no value returned"}
    tol = max(case.abs_tol, case.rel_tol * abs(truth["result"]))
    err = abs(value - truth["result"])
    missing = [m for m in truth["mention"] if m.lower() not in text]
    if err > tol + 1e-12:
        return {"correct": False, "reason": f"off by {err:.4g} (tolerance {tol:.3g})"}
    if missing:
        return {"correct": False, "reason": f"value right but answer omits {missing}"}
    return {"correct": True, "reason": f"within tolerance (error {err:.2g})"}
