"""The status page's web server: what the pipeline has done, and a way to try the live model."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from flask import Flask, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from pipeline.settings import Settings

from .status import StatusReader

CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
NUMERIC = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
PREDICTIONS_PER_HOUR = 60


class RateLimiter:
    """At most `limit` events per `window_seconds` for each key. In memory; fine for one process."""

    def __init__(self, limit: int, window_seconds: float, clock=time.monotonic):
        self.limit, self.window, self._clock = limit, window_seconds, clock
        self._events: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            events = self._events[key]
            while events and now - events[0] >= self.window:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(now)
            return True


def clean_customer(payload) -> dict:
    """Checks a customer sent by the form. Raises ValueError with a message fit to show."""
    if not isinstance(payload, dict):
        raise ValueError("Send the customer as a JSON object.")
    customer = {}
    for field in CATEGORICAL:
        value = payload.get(field)
        if not isinstance(value, str) or not 0 < len(value) <= 40:
            raise ValueError(f"'{field}' is missing or not text.")
        customer[field] = value
    for field in NUMERIC:
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"'{field}' is missing or not a number.")
        customer[field] = value
    if not 17 <= customer["age"] <= 100:
        raise ValueError("Age must be between 17 and 100.")
    return customer


def create_app(reader: StatusReader | None = None, runtime=None, endpoint_name: str = "", static_dir: Path | None = None) -> Flask:
    """`reader` and `runtime` are None when the app has no AWS access yet."""
    app = Flask(__name__, static_folder=None)
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)
    limiter = RateLimiter(PREDICTIONS_PER_HOUR, 3600)

    def fail(message: str, status: int):
        return jsonify({"error": message}), status

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException):
        if request.path.startswith("/api/"):
            return fail(error.description or error.name, error.code or 500)
        return error

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "connected": reader is not None})

    @app.get("/api/status")
    def status():
        if reader is None:
            return jsonify({"connected": False, "available": False, "runs": [], "versions": [], "endpoint": None})
        return jsonify({"connected": True, **reader.status()})

    @app.post("/api/predict")
    def predict():
        if runtime is None:
            return fail("The model isn't connected yet.", 503)
        try:
            customer = clean_customer(request.get_json(silent=True))
        except ValueError as error:
            return fail(str(error), 400)
        if not limiter.allow(request.remote_addr or "unknown"):
            return fail("You've reached this demo's hourly limit. Come back in a little while.", 429)
        try:
            response = runtime.invoke_endpoint(
                EndpointName=endpoint_name,
                ContentType="application/json",
                Accept="application/json",
                Body=json.dumps({"instances": [customer]}),
            )
            answer = json.loads(response["Body"].read())
            prediction = answer["predictions"][0]
            return jsonify(
                {
                    "probability": float(prediction["probability"]),
                    "will_subscribe": bool(prediction["will_subscribe"]),
                    "threshold": float(answer["threshold"]),
                }
            )
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code", "")
            if code == "ValidationError":
                return fail("No model is deployed right now.", 503)
            if code in {"ThrottlingException", "ModelNotReadyException", "ServiceUnavailable"}:
                return fail("The model is starting up after a quiet spell. Try again in a few seconds.", 503)
            return fail("The model service returned an error.", 502)
        except (BotoCoreError, KeyError, IndexError, TypeError, ValueError):
            return fail("The model didn't answer. It may be starting up; try again in a few seconds.", 504)

    if static_dir:
        folder = static_dir.resolve()

        @app.get("/")
        @app.get("/<path:path>")
        def frontend(path: str = "index.html"):
            if path.startswith("api/"):
                abort(404)
            return send_from_directory(folder, path if (folder / path).is_file() else "index.html")

    return app


def from_env() -> Flask:
    """Builds the app from environment variables, as the container runs it."""
    static = os.environ.get("STATIC_DIR")
    static_dir = Path(static) if static else None
    if not os.environ.get("AWS_ACCESS_KEY_ID"):
        return create_app(static_dir=static_dir)  # runs, and says it is not connected
    session = boto3.session.Session(region_name=os.environ.get("AWS_REGION", "us-west-2"))
    settings = None
    for _ in range(3):
        try:
            # The access key tells us which AWS account, and so which bucket, to read.
            settings = Settings.from_aws(session)
            break
        except Exception:  # noqa: BLE001 - whatever went wrong, the page must still start
            time.sleep(2)
    if settings is None:
        return create_app(static_dir=static_dir)
    patient = Config(connect_timeout=5, read_timeout=70, retries={"total_max_attempts": 1})
    reader = StatusReader(settings, session.client("sagemaker"), session.client("s3"))
    return create_app(reader, session.client("sagemaker-runtime", config=patient), settings.endpoint_name, static_dir)
