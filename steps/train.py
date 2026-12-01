"""Pipeline step 2: train the model.

Inputs   <train>/train.csv, <validation>/validation.csv
Outputs  <model>/model.tar.gz      the archive a SageMaker endpoint loads, holding
                                     model.joblib      preprocessing and model in one scikit-learn pipeline
                                     model_info.json   how it was trained and how it did on validation data
         <report>/model_info.json  the same notes, readable without unpacking the model

This runs as a SageMaker processing job, like the other steps, not as a training
job. A model this small needs nothing a training job adds, and a new AWS account
often has no allowance for training jobs at all. So the script packs model.tar.gz
itself, which a training job would otherwise have done for it.
"""

from __future__ import annotations

import argparse
import tarfile
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from common import CATEGORICAL, FEATURES, NUMERIC, TARGET, write_json


def build(learning_rate: float, max_iter: int, max_depth: int, seed: int = 42) -> Pipeline:
    # Categories become integer codes; one the model has never seen becomes "missing",
    # which gradient boosting handles natively. Keeping this inside the pipeline means
    # the endpoint applies exactly the preprocessing the model was trained with.
    encode = ColumnTransformer(
        [("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), CATEGORICAL)],
        remainder="passthrough",
    )
    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_depth=max_depth,
        categorical_features=list(range(len(CATEGORICAL))),
        # About one call in nine ends in a yes; weighting keeps the model from ignoring them.
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.15,
        random_state=seed,
    )
    return Pipeline([("encode", encode), ("model", model)])


def load(path: Path):
    data = pd.read_csv(path)
    return data[CATEGORICAL + NUMERIC], (data[TARGET] == "yes").astype(int)


def best_threshold(labels, scores) -> float:
    """The cut-off with the best F1 score for "yes" on validation data."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[int(np.argmax(f1[:-1]))]) if len(thresholds) else 0.5


def pack(pipeline: Pipeline, info: dict, archive: Path) -> None:
    """Writes the model and its notes as the model.tar.gz an endpoint expects: both files at the top level."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        joblib.dump(pipeline, Path(folder) / "model.joblib")
        write_json(Path(folder) / "model_info.json", info)
        with tarfile.open(archive, "w:gz") as tar:
            for name in ("model.joblib", "model_info.json"):
                tar.add(Path(folder) / name, arcname=name)


def run(
    train_dir: Path,
    validation_dir: Path,
    model_dir: Path,
    learning_rate: float,
    max_iter: int,
    max_depth: int,
    report_dir: Path | None = None,
) -> dict:
    features, labels = load(train_dir / "train.csv")
    validation_features, validation_labels = load(validation_dir / "validation.csv")

    pipeline = build(learning_rate, max_iter, max_depth)
    pipeline.fit(features, labels)

    scores = pipeline.predict_proba(validation_features)[:, 1]
    info = {
        "features": FEATURES,
        "threshold": round(best_threshold(validation_labels, scores), 4),
        "training_rows": int(len(features)),
        "training_yes_rate": round(float(labels.mean()), 4),
        "validation_auc": round(float(roc_auc_score(validation_labels, scores)), 4),
        "validation_average_precision": round(float(average_precision_score(validation_labels, scores)), 4),
        "hyperparameters": {"learning_rate": learning_rate, "max_iter": max_iter, "max_depth": max_depth},
        "iterations_used": int(pipeline.named_steps["model"].n_iter_),
        "scikit_learn": sklearn.__version__,
    }
    pack(pipeline, info, model_dir / "model.tar.gz")
    if report_dir:
        report_dir.mkdir(parents=True, exist_ok=True)
        write_json(report_dir / "model_info.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("/opt/ml/processing/train"))
    parser.add_argument("--validation", type=Path, default=Path("/opt/ml/processing/validation"))
    parser.add_argument("--model-dir", type=Path, default=Path("/opt/ml/processing/model"))
    parser.add_argument("--report-dir", type=Path, default=Path("/opt/ml/processing/report"))
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=6)
    args = parser.parse_args()
    result = run(
        args.train, args.validation, args.model_dir, args.learning_rate, args.max_iter, args.max_depth, args.report_dir
    )
    # For whoever reads the job's log.
    print(f"validation_auc={result['validation_auc']}")
    print(f"validation_average_precision={result['validation_average_precision']}")
