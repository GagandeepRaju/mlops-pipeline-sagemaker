"""What every pipeline step needs to know about the data.

The dataset is the UCI Bank Marketing data (Moro, Cortez and Rita, 2014): one
row per phone call in a Portuguese bank's campaign to sell term deposits, with
whether the customer said yes. The rows are in date order, May 2008 to
November 2010, which lets the pipeline treat it as data that arrives over time.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "y"

CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUMERIC = [
    "age", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
]
FEATURES = CATEGORICAL + NUMERIC

# "duration" is the length of the call. It is only known after the call, when
# the answer is known too, so a model meant to pick whom to call must not use it.
LEAKY = ["duration"]

RAW_COLUMNS = FEATURES + LEAKY + [TARGET]

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def read_raw(path: Path | str) -> pd.DataFrame:
    """Reads the raw file as published (semicolon-separated, quoted text)."""
    return pd.read_csv(path, sep=";")


def validate(data: pd.DataFrame) -> list[str]:
    """Returns the problems found in a raw table. An empty list means it is usable."""
    problems = []
    missing = [column for column in RAW_COLUMNS if column not in data.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]
    if len(data) < 1000:
        problems.append(f"only {len(data)} rows; expected thousands")
    for column in NUMERIC:
        if not pd.api.types.is_numeric_dtype(data[column]):
            problems.append(f"{column} is not numeric")
        elif data[column].isna().mean() > 0.01:
            problems.append(f"{column} has more than 1% missing values")
    if pd.api.types.is_numeric_dtype(data["age"]) and not data["age"].between(15, 110).all():
        problems.append("age has values outside 15 to 110")
    labels = set(data[TARGET].dropna().unique())
    if not labels <= {"yes", "no"}:
        problems.append(f"{TARGET} has values other than yes/no: {sorted(labels - {'yes', 'no'})}")
    elif labels != {"yes", "no"}:
        problems.append(f"{TARGET} has only one class")
    unknown_months = set(data["month"].unique()) - set(MONTHS)
    if unknown_months:
        problems.append(f"month has unexpected values: {sorted(unknown_months)}")
    return problems


def add_period(data: pd.DataFrame) -> pd.DataFrame:
    """Numbers the calendar months in the order they occur: 1, 2, 3...

    The file has a month column but no year. Because the rows are in date
    order, a new period starts each time the month changes.
    """
    changed = data["month"].ne(data["month"].shift())
    return data.assign(period=changed.cumsum().astype(int))


def period_labels(data: pd.DataFrame, first_year: int = 2008) -> dict[int, str]:
    """Names each period, such as {1: "May 2008", 2: "Jun 2008"}. The year goes up when the month wraps."""
    labels, year, previous = {}, first_year, -1
    for period, month in data.groupby("period")["month"].first().items():
        index = MONTHS.index(month)
        if index < previous:
            year += 1
        previous = index
        labels[int(period)] = f"{month.capitalize()} {year}"
    return labels


# --- Drift ---------------------------------------------------------------------


def profile(data: pd.DataFrame, bins: int = 10) -> dict:
    """Summarises each feature's distribution, as the reference for drift checks."""
    summary: dict = {}
    for column in NUMERIC:
        edges = np.unique(np.quantile(data[column].dropna(), np.linspace(0, 1, bins + 1)))
        inner = [float(edge) for edge in edges[1:-1]]
        summary[column] = {"type": "numeric", "edges": inner, "shares": _numeric_shares(data[column], inner)}
    for column in CATEGORICAL:
        shares = data[column].value_counts(normalize=True)
        summary[column] = {"type": "categorical", "shares": {str(k): float(v) for k, v in shares.items()}}
    return summary


def _numeric_shares(values: pd.Series, inner_edges: list[float]) -> list[float]:
    counts = np.bincount(np.searchsorted(inner_edges, values.dropna(), side="right"), minlength=len(inner_edges) + 1)
    return [float(count) for count in counts / max(1, counts.sum())]


def drift(reference: dict, data: pd.DataFrame) -> dict[str, float]:
    """Population stability index of each feature in `data` against a reference profile.

    The index is 0 when the two distributions match. By convention, below 0.1
    is stable, 0.1 to 0.25 is a moderate shift, and above 0.25 is a large one.
    """
    result = {}
    for column, expected in reference.items():
        if expected["type"] == "numeric":
            before = expected["shares"]
            after = _numeric_shares(data[column], expected["edges"])
        else:
            observed = data[column].astype(str).value_counts(normalize=True)
            keys = sorted(set(expected["shares"]) | set(observed.index))
            before = [expected["shares"].get(key, 0.0) for key in keys]
            after = [float(observed.get(key, 0.0)) for key in keys]
        result[column] = round(_psi(before, after), 4)
    return result


def _psi(before: list[float], after: list[float], floor: float = 1e-3) -> float:
    total = 0.0
    for b, a in zip(before, after):
        b, a = max(b, floor), max(a, floor)
        total += (a - b) * math.log(a / b)
    return total


def write_json(path: Path | str, content: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2))
