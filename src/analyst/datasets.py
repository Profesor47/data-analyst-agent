"""Tables the agent can analyse.

All four ship with statsmodels, so the project needs no downloads and the
evaluation is reproducible on any machine.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TableInfo:
    name: str
    description: str
    grain: str


TABLES: dict[str, TableInfo] = {
    "macrodata": TableInfo(
        "macrodata",
        "US macroeconomic series, 1959Q1-2009Q3. realgdp, realcons, realinv, realgovt and realdpi are in "
        "billions of chained 2005 dollars; cpi is the consumer price index; m1 is the money stock; tbilrate is "
        "the 3-month Treasury bill rate (%); unemp is the unemployment rate (%); pop is population (millions); "
        "infl is the annualised inflation rate (%); realint is the real interest rate (%).",
        "one row per quarter (columns year and quarter)",
    ),
    "statecrime": TableInfo(
        "statecrime",
        "US state crime and demographics, 2009. violent and murder are rates per 100,000 people; hs_grad, "
        "poverty, single, white and urban are percentages. Includes the District of Columbia.",
        "one row per state; the state name is the index",
    ),
    "fair": TableInfo(
        "fair",
        "Survey of married women (Redbook magazine, 1974). rate_marriage 1 (very poor) to 5 (very good); age and "
        "yrs_married in years; children count; religious 1 (not) to 4 (strongly); educ in years; occupation codes "
        "1-6; affairs is a measure of time spent in extramarital affairs (0 = none).",
        "one row per respondent",
    ),
    "grunfeld": TableInfo(
        "grunfeld",
        "Grunfeld investment data, 11 large US firms, 1935-1954. invest is gross investment, value is the market "
        "value of the firm, capital is the stock of plant and equipment (all in millions of 1947 dollars).",
        "one row per firm and year",
    ),
}


def load_tables() -> dict[str, pd.DataFrame]:
    import statsmodels.api as sm
    out = {}
    for name in TABLES:
        df = getattr(sm.datasets, name).load_pandas().data.copy()
        if name == "macrodata":
            df[["year", "quarter"]] = df[["year", "quarter"]].astype(int)
        if name == "grunfeld":
            df["year"] = df["year"].astype(int)
        if name == "statecrime":
            df.index.name = "state"
        out[name] = df
    return out
