"""Runs the pipeline's steps on this machine, with folders standing in for S3.

    python -m pipeline.local data/bank-additional-full.csv --work /tmp/run

It is the same code SageMaker runs, so this is the quick way to check a change
before paying for a real run. An earlier run's model can be passed as the champion.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import evaluate  # noqa: E402
import prepare  # noqa: E402
import train  # noqa: E402


def run(raw_csv: Path, work: Path, data_through: int = 0, champion: Path | None = None) -> dict:
    shutil.rmtree(work, ignore_errors=True)
    (work / "input").mkdir(parents=True)
    shutil.copy(raw_csv, work / "input" / raw_csv.name)

    data_report = prepare.run(work / "input", work / "prepared", data_through, 0.15, 0.15)
    info = train.run(work / "prepared" / "train", work / "prepared" / "validation", work / "model", 0.06, 300, 6)

    # SageMaker would do this packing itself at the end of the training job.
    (work / "packed").mkdir()
    with tarfile.open(work / "packed" / "model.tar.gz", "w:gz") as tar:
        for file in (work / "model").iterdir():
            tar.add(file, arcname=file.name)

    champion_dir = work / "champion"
    champion_dir.mkdir()
    if champion:
        shutil.copy(champion, champion_dir / "model.tar.gz")
    evaluation = evaluate.run(work / "packed", champion_dir, work / "prepared" / "test", work / "evaluation")
    return {"data": data_report, "training": info, "evaluation": evaluation, "model": work / "packed" / "model.tar.gz"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("--work", type=Path, default=Path("/tmp/mlops-local"))
    parser.add_argument("--data-through", type=int, default=0)
    parser.add_argument("--champion", type=Path)
    parser.add_argument("--min-auc", type=float, default=0.0, help="Exit with an error below this test AUC")
    args = parser.parse_args()
    result = run(args.raw_csv, args.work, args.data_through, args.champion)
    print("Data:      ", result["data"]["data_from"], "to", result["data"]["data_through"]["label"], {k: v["rows"] for k, v in result["data"]["splits"].items()})
    print("Drift:     ", result["data"]["drift"]["features_over_0_25"])
    print("Challenger:", result["evaluation"]["challenger"])
    print("Champion:  ", result["evaluation"]["champion"])
    print("Gate:      ", result["evaluation"]["gate"])
    if result["evaluation"]["gate"]["auc"] < args.min_auc:
        sys.exit(f"Test AUC is below {args.min_auc}")
