"""Serving code for the SageMaker endpoint (scikit-learn container).

The container calls these four functions: load the model once, then for each
request parse it, predict, and format the answer.

Request   {"instances": [{"age": 41, "job": "technician", ...}, ...]}
Response  {"predictions": [{"probability": 0.31, "will_subscribe": false}, ...], "threshold": 0.47}
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
MAX_INSTANCES = 500


def model_fn(model_dir):
    folder = Path(model_dir)
    info_file = folder / "model_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    return {"pipeline": joblib.load(folder / "model.joblib"), "threshold": float(info.get("threshold", 0.5))}


def input_fn(body, content_type="application/json"):
    if content_type.split(";")[0].strip() != "application/json":
        raise ValueError(f"Unsupported content type {content_type}; send application/json")
    payload = json.loads(body)
    instances = payload.get("instances") if isinstance(payload, dict) else payload
    if not isinstance(instances, list) or not instances:
        raise ValueError('Send {"instances": [{...}, ...]} with at least one customer')
    if len(instances) > MAX_INSTANCES:
        raise ValueError(f"At most {MAX_INSTANCES} customers per request")
    frame = pd.DataFrame(instances)
    missing = [column for column in CATEGORICAL + NUMERIC if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing fields: {', '.join(missing)}")
    frame = frame[CATEGORICAL + NUMERIC].copy()
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    for column in CATEGORICAL:
        frame[column] = frame[column].astype(str)
    return frame


def predict_fn(frame, model):
    probabilities = model["pipeline"].predict_proba(frame)[:, 1]
    return {"probabilities": probabilities, "threshold": model["threshold"]}


def output_fn(prediction, accept="application/json"):
    threshold = prediction["threshold"]
    body = {
        "predictions": [
            {"probability": round(float(p), 4), "will_subscribe": bool(p >= threshold)}
            for p in prediction["probabilities"]
        ],
        "threshold": round(threshold, 4),
    }
    return json.dumps(body), "application/json"
