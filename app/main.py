"""The status page's web server: what the pipeline has done, and a way to try the live model."""

from __future__ import annotations

import datetime as dt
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
# The endpoint is billed per request, so the page asks it for at most this many
# predictions a day, whoever is asking. A day runs midnight to midnight, UTC.
PREDICTIONS_PER_DAY = 20
# And one visitor can't use up the whole day's allowance in one go.
PREDICTIONS_PER_VISITOR_PER_HOUR = 5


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


class DailyCap:
    """At most `limit` events per UTC day, counted across all visitors.

    Given a folder, the count is kept in a small file there, so restarting or
    redeploying the page doesn't hand out a fresh allowance for the same day.
    """

    def __init__(self, limit: int, folder: Path | None = None, today=None):
        self.limit = limit
        self._today = today or (lambda: dt.datetime.now(dt.timezone.utc).date().isoformat())
        self._file = folder / "predictions-today.json" if folder else None
        self._lock = threading.Lock()
        self._day, self._count = self._load()

    def _load(self) -> tuple[str, int]:
        try:
            saved = json.loads(self._file.read_text())
            return str(saved["day"]), max(0, int(saved["count"]))
        except (AttributeError, OSError, ValueError, KeyError, TypeError):
            return "", 0  # no file yet, or one we can't read: start counting from here

    def _save(self) -> None:
        if not self._file:
            return
        try:
            draft = self._file.with_suffix(".tmp")
            draft.write_text(json.dumps({"day": self._day, "count": self._count}))
            os.replace(draft, self._file)
        except OSError:
            pass  # the count in memory still holds until the next restart

    def _roll(self) -> None:
        day = self._today()
        if day != self._day:
            self._day, self._count = day, 0

    def take(self) -> bool:
        """Uses one of today's events if any are left."""
        with self._lock:
            self._roll()
            if self._count >= self.limit:
                return False
            self._count += 1
            self._save()
            return True

    def left(self) -> int:
        with self._lock:
            self._roll()
            return max(0, self.limit - self._count)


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


def create_app(
    reader: StatusReader | None = None,
    runtime=None,
    endpoint_name: str = "",
    static_dir: Path | None = None,
    daily_cap: DailyCap | None = None,
) -> Flask:
    """`reader` and `runtime` are None when the app has no AWS access yet."""
    app = Flask(__name__, static_folder=None)
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)
    limiter = RateLimiter(PREDICTIONS_PER_VISITOR_PER_HOUR, 3600)
    cap = daily_cap or DailyCap(PREDICTIONS_PER_DAY)

    def fail(message: str, status: int):
        return jsonify({"error": message}), status

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException):
        if request.path.startswith("/api/"):
            return fail(error.description or error.name, error.code or 500)
        return error

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "connected": reader is not None, "predictions_left_today": cap.left()})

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
        # Checked last, so a refused or malformed request doesn't use up the day's allowance.
        if not cap.take():
            return fail(
                f"This demo answers {cap.limit} predictions a day, and today's are used up. "
                "It starts again at midnight UTC.",
                429,
            )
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
    state = os.environ.get("STATE_DIR")
    cap = DailyCap(PREDICTIONS_PER_DAY, Path(state) if state and Path(state).is_dir() else None)
    if not os.environ.get("AWS_ACCESS_KEY_ID"):
        return create_app(static_dir=static_dir, daily_cap=cap)  # runs, and says it is not connected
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
        return create_app(static_dir=static_dir, daily_cap=cap)
    patient = Config(connect_timeout=5, read_timeout=70, retries={"total_max_attempts": 1})
    reader = StatusReader(settings, session.client("sagemaker"), session.client("s3"))
    return create_app(reader, session.client("sagemaker-runtime", config=patient), settings.endpoint_name, static_dir, cap)
