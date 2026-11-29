"""Pipeline step 3: test the new model, and the one in production, on the newest data.

Inputs   <model>/model.tar.gz      the model just trained (the challenger)
         <champion>/model.tar.gz   the model in production, if there is one
         <test>/test.csv           rows newer than anything either model was trained on
Output   <output>/evaluation.json

The pipeline's quality gate reads the "gate" section of evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import CATEGORICAL, NUMERIC, TARGET, write_json


def unpack(archive: Path):
    """Loads a model and its training notes from a model.tar.gz."""
    folder = Path(tempfile.mkdtemp())
    with tarfile.open(archive) as tar:
        tar.extractall(folder)
    info_file = folder / "model_info.json"
    return joblib.load(folder / "model.joblib"), json.loads(info_file.read_text()) if info_file.exists() else {}


def measure(model, info: dict, features: pd.DataFrame, labels: pd.Series) -> dict:
    scores = model.predict_proba(features)[:, 1]
    threshold = float(info.get("threshold", 0.5))
    flagged = scores >= threshold
    hits = int((flagged & (labels == 1)).sum())
    # What a campaign manager cares about: if we only call the 20% of customers
    # the model ranks highest, what share of all the "yes" answers do we reach?
    top = np.argsort(-scores)[: max(1, int(round(0.2 * len(scores))))]
    return {
        "auc": round(float(roc_auc_score(labels, scores)), 4),
        "average_precision": round(float(average_precision_score(labels, scores)), 4),
        "yes_reached_calling_top_20_percent": round(float(labels.iloc[top].sum() / max(1, labels.sum())), 4),
        "threshold": round(threshold, 4),
        "precision": round(hits / max(1, int(flagged.sum())), 4),
        "recall": round(hits / max(1, int(labels.sum())), 4),
    }


def run(model_dir: Path, champion_dir: Path, test_dir: Path, output_dir: Path) -> dict:
    data = pd.read_csv(test_dir / "test.csv")
    features, labels = data[CATEGORICAL + NUMERIC], (data[TARGET] == "yes").astype(int)

    model, info = unpack(model_dir / "model.tar.gz")
    challenger = measure(model, info, features, labels)

    champion = None
    champion_file = champion_dir / "model.tar.gz"
    if champion_file.exists():
        champion = measure(*unpack(champion_file), features, labels)

    report = {
        "test_rows": int(len(data)),
        "test_yes_rate": round(float(labels.mean()), 4),
        "challenger": challenger,
        "champion": champion,
        "training": info,
        # The first model has nothing to beat, so its margin counts as zero.
        "gate": {
            "auc": challenger["auc"],
            "auc_margin_over_champion": round(challenger["auc"] - champion["auc"], 4) if champion else 0.0,
        },
        # SageMaker's model registry shows metrics given in this shape.
        "binary_classification_metrics": {
            "auc": {"value": challenger["auc"], "standard_deviation": "NaN"},
            "precision": {"value": challenger["precision"], "standard_deviation": "NaN"},
            "recall": {"value": challenger["recall"], "standard_deviation": "NaN"},
        },
    }
    write_json(output_dir / "evaluation.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/opt/ml/processing/model"))
    parser.add_argument("--champion", type=Path, default=Path("/opt/ml/processing/champion"))
    parser.add_argument("--test", type=Path, default=Path("/opt/ml/processing/test"))
    parser.add_argument("--output", type=Path, default=Path("/opt/ml/processing/evaluation"))
    args = parser.parse_args()
    result = run(args.model, args.champion, args.test, args.output)
    print("Challenger:", result["challenger"])
    print("Champion:  ", result["champion"])
    print("Gate:      ", result["gate"])
