"""Pipeline step 1: check the raw data, cut it at "today", and split it.

Inputs   <input>/bank-additional-full.csv
Outputs  <output>/train/train.csv, validation/validation.csv, test/test.csv
         <output>/report/data_report.json   what was checked and found
         <output>/report/profile.json       feature distributions of the training data

The step fails, and so stops the pipeline, if the data does not pass validation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from common import (FEATURES, TARGET, add_period, drift, period_labels, profile, read_raw, validate, write_json)

# The drift check compares at least this many of the newest rows with everything older.
NEWEST_ROWS = 1000


def assign_split(row_numbers: np.ndarray, validation_share: float, test_share: float) -> np.ndarray:
    """Decides each row's split from its position in the file, the same way on every run.

    A row that is in the test split today was in the test split of every earlier
    run too. That is what makes the comparison with the model in production
    fair: neither model has ever been trained on a test row.
    """
    bucket = (row_numbers.astype(np.uint64) * np.uint64(2654435761) % np.uint64(10000)) / 10000.0
    return np.where(bucket < test_share, "test", np.where(bucket < test_share + validation_share, "validation", "train"))


def newest_periods(data, minimum_rows: int) -> int:
    """The first of the most recent periods that together hold at least `minimum_rows` rows."""
    counts = data["period"].value_counts().sort_index(ascending=False)
    total = 0
    for period, count in counts.items():
        total += count
        if total >= minimum_rows:
            return int(period)
    return int(counts.index.min())


def run(input_dir: Path, output_dir: Path, data_through: int, validation_share: float, test_share: float) -> dict:
    files = sorted(input_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV file found in {input_dir}")
    raw = read_raw(files[0])

    problems = validate(raw)
    if problems:
        write_json(output_dir / "report" / "data_report.json", {"valid": False, "problems": problems})
        raise SystemExit("The data failed validation: " + "; ".join(problems))

    data = add_period(raw)
    data["split"] = assign_split(np.arange(len(data)), validation_share, test_share)
    labels = period_labels(data)
    last_period = int(data["period"].max())
    # "Data through period N" simulates running the pipeline at an earlier date.
    through = last_period if data_through <= 0 else min(data_through, last_period)
    data = data[data["period"] <= through]

    parts = {name: data[data["split"] == name] for name in ("train", "validation", "test")}
    for name, part in parts.items():
        if part[TARGET].nunique() < 2:
            raise SystemExit(f"The {name} split has only one class; use more data.")
        folder = output_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        part[FEATURES + [TARGET]].to_csv(folder / f"{name}.csv", index=False)

    # Drift: have the newest calls moved away from everything that came before?
    newest_from = newest_periods(data, NEWEST_ROWS)
    newest, earlier = data[data["period"] >= newest_from], data[data["period"] < newest_from]
    shift = drift(profile(earlier), newest) if len(earlier) else {}
    report = {
        "valid": True,
        "problems": [],
        "source_rows": int(len(raw)),
        "rows_used": int(len(data)),
        "data_from": labels[int(data["period"].min())],
        "data_through": {"period": through, "label": labels[through], "of_periods": last_period},
        "yes_rate": round(float((data[TARGET] == "yes").mean()), 4),
        "splits": {
            name: {"rows": int(len(part)), "yes_rate": round(float((part[TARGET] == "yes").mean()), 4)}
            for name, part in parts.items()
        },
        "drift": {
            "method": "population stability index of the newest calls against all earlier calls",
            "newest": {"from": labels[newest_from], "rows": int(len(newest)), "yes_rate": round(float((newest[TARGET] == "yes").mean()), 4)},
            "earlier": {"rows": int(len(earlier)), "yes_rate": round(float((earlier[TARGET] == "yes").mean()), 4) if len(earlier) else None},
            "by_feature": dict(sorted(shift.items(), key=lambda item: -item[1])),
            "largest": max(shift.values()) if shift else 0.0,
            "features_over_0_25": sorted(name for name, value in shift.items() if value > 0.25),
        },
    }
    write_json(output_dir / "report" / "data_report.json", report)
    write_json(output_dir / "report" / "profile.json", profile(parts["train"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/opt/ml/processing/input/data"))
    parser.add_argument("--output", type=Path, default=Path("/opt/ml/processing/output"))
    parser.add_argument("--data-through", type=int, default=0, help="Use periods 1..N only; 0 means all")
    parser.add_argument("--validation-share", type=float, default=0.15)
    parser.add_argument("--test-share", type=float, default=0.15)
    args = parser.parse_args()
    result = run(args.input, args.output, args.data_through, args.validation_share, args.test_share)
    print("Data", result["data_from"], "to", result["data_through"]["label"], "|", {k: v["rows"] for k, v in result["splits"].items()})
    print("Largest drift:", result["drift"]["largest"], result["drift"]["features_over_0_25"])
    sys.exit(0)
