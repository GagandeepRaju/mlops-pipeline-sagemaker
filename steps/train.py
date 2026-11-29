"""Pipeline step 2: train the model.

Inputs   <train>/train.csv, <validation>/validation.csv
Outputs  <model>/model.joblib      preprocessing and model in one scikit-learn pipeline
         <model>/model_info.json   how it was trained and how it did on validation data

SageMaker packs everything in <model> into model.tar.gz.
"""

from __future__ import annotations

import argparse
import os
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


def run(train_dir: Path, validation_dir: Path, model_dir: Path, learning_rate: float, max_iter: int, max_depth: int) -> dict:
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
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / "model.joblib")
    write_json(model_dir / "model_info.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")))
    parser.add_argument("--validation", type=Path, default=Path(os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation")))
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model")))
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=6)
    args = parser.parse_args()
    result = run(args.train, args.validation, args.model_dir, args.learning_rate, args.max_iter, args.max_depth)
    # SageMaker picks these lines out of the log as the training job's metrics.
    print(f"validation_auc={result['validation_auc']}")
    print(f"validation_average_precision={result['validation_average_precision']}")
