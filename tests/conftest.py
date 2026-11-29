import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "steps"))

from common import CATEGORICAL, MONTHS, NUMERIC  # noqa: E402


def make_raw(rows: int = 6000, seed: int = 0) -> pd.DataFrame:
    """A synthetic table shaped like the real file, with a learnable signal.

    Tests use it so they run anywhere without downloading the dataset. The
    months run in order, and the later ones differ from the earlier ones, as in
    the real data.
    """
    rng = np.random.default_rng(seed)
    month_order = ["may", "jun", "jul", "aug", "oct", "nov", "mar", "apr"]
    month = np.repeat(month_order, rows // len(month_order) + 1)[:rows]
    late = np.isin(month, ["mar", "apr"])
    data = pd.DataFrame(
        {
            "age": rng.integers(18, 80, rows),
            "job": rng.choice(["admin.", "technician", "retired", "student"], rows),
            "marital": rng.choice(["married", "single", "divorced"], rows),
            "education": rng.choice(["basic.9y", "high.school", "university.degree"], rows),
            "default": rng.choice(["no", "unknown"], rows),
            "housing": rng.choice(["yes", "no"], rows),
            "loan": rng.choice(["yes", "no"], rows),
            "contact": np.where(late, "cellular", rng.choice(["cellular", "telephone"], rows)),
            "month": month,
            "day_of_week": rng.choice(["mon", "tue", "wed", "thu", "fri"], rows),
            "duration": rng.integers(10, 900, rows),
            "campaign": rng.integers(1, 8, rows),
            "pdays": rng.choice([999, 3, 6], rows, p=[0.9, 0.05, 0.05]),
            "previous": rng.integers(0, 3, rows),
            "poutcome": rng.choice(["nonexistent", "failure", "success"], rows, p=[0.8, 0.12, 0.08]),
            "emp.var.rate": np.where(late, -1.8, 1.1),
            "cons.price.idx": np.where(late, 92.9, 93.99),
            "cons.conf.idx": np.where(late, -46.2, -36.4),
            "euribor3m": np.where(late, 1.3, 4.86) + rng.normal(0, 0.02, rows),
            "nr.employed": np.where(late, 5099.0, 5191.0),
        }
    )
    # Students, retired people and earlier successes say yes more often; so do late months.
    chance = 0.05 + 0.25 * data["job"].isin(["student", "retired"]) + 0.4 * (data["poutcome"] == "success") + 0.15 * late
    data["y"] = np.where(rng.random(rows) < chance, "yes", "no")
    assert set(CATEGORICAL + NUMERIC) <= set(data.columns) and set(month_order) <= set(MONTHS)
    return data


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory, raw) -> Path:
    folder = tmp_path_factory.mktemp("raw")
    raw.to_csv(folder / "bank-additional-full.csv", sep=";", index=False)
    return folder


@pytest.fixture(scope="session")
def local_run(tmp_path_factory, raw_dir):
    """One full local run of the pipeline, shared by the tests that inspect its outputs."""
    from pipeline.local import run

    return run(raw_dir / "bank-additional-full.csv", tmp_path_factory.mktemp("run") / "work")
