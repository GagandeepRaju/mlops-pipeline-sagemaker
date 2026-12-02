"""Tests of the status page's backend, with fakes standing in for AWS."""

import datetime as dt
import io
import json

import pytest
from botocore.exceptions import ClientError

from app.main import PREDICTIONS_PER_DAY, DailyCap, RateLimiter, clean_customer, create_app
from app.status import StatusReader
from pipeline.deploy import SMOKE_TEST
from pipeline.settings import Settings

SETTINGS = Settings(account="123456789012")
T0 = dt.datetime(2026, 11, 29, 20, 0, tzinfo=dt.timezone.utc)


def at(minutes):
    return T0 + dt.timedelta(minutes=minutes)


def error(code):
    return ClientError({"Error": {"Code": code, "Message": "arn:aws:secret-detail"}}, "Operation")


def step(name, status="Succeeded", start=0, end=3):
    return {"StepName": name, "StepStatus": status, "StartTime": at(start), "EndTime": at(end)}


class FakeAws:
    """Plays both the SageMaker and the S3 client."""

    def __init__(self):
        self.calls = 0
        self.fail_with = None
        self.pipeline_exists = True
        self.endpoint = {"EndpointStatus": "InService", "EndpointConfigName": "mlops-bank-v2-1700000000", "LastModifiedTime": at(60)}
        self.executions = [
            {"PipelineExecutionArn": "arn:pipeline/execution/run3", "PipelineExecutionStatus": "Executing", "StartTime": at(100)},
            {"PipelineExecutionArn": "arn:pipeline/execution/run2", "PipelineExecutionStatus": "Failed", "StartTime": at(50), "LastModifiedTime": at(62)},
            {"PipelineExecutionArn": "arn:pipeline/execution/run1", "PipelineExecutionStatus": "Succeeded", "StartTime": at(0), "LastModifiedTime": at(14)},
        ]
        self.steps = {
            "run1": [step("PrepareData"), step("TrainModel", start=3, end=7), step("EvaluateModel", start=7, end=11),
                     step("QualityGate", start=11, end=11), step("RegisterModel", start=11, end=12)],
            "run2": [step("PrepareData"), step("TrainModel"), step("EvaluateModel"), step("QualityGate"),
                     step("GateFailed", status="Failed")],
            "run3": [step("PrepareData"), {"StepName": "TrainModel", "StepStatus": "Executing", "StartTime": at(104)}],
        }
        evaluation = {"challenger": {"auc": 0.81, "yes_reached_calling_top_20_percent": 0.66}, "champion": None,
                      "gate": {"auc": 0.81, "auc_margin_over_champion": 0.0}, "test_rows": 6179}
        self.files = {
            "runs/run1/evaluation/evaluation.json": evaluation,
            "runs/run1/prepare/report/data_report.json": {
                "rows_used": 41188, "data_from": "May 2008", "data_through": {"label": "Nov 2010"}, "yes_rate": 0.11,
                "drift": {"by_feature": {"euribor3m": 9.8, "age": 0.3}, "newest": {"from": "Jul 2010", "rows": 1179, "yes_rate": 0.5}},
            },
        }
        self.packages = [
            {"ModelPackageArn": "arn:package/2", "ModelPackageVersion": 2, "ModelApprovalStatus": "Approved", "CreationTime": at(12),
             "CustomerMetadataProperties": {"git_commit": "abc123", "pipeline_execution": "run1"}},
        ]

    def _call(self):
        self.calls += 1
        if self.fail_with:
            raise self.fail_with

    def list_pipeline_executions(self, **_):
        self._call()
        if not self.pipeline_exists:
            raise error("ResourceNotFound")
        return {"PipelineExecutionSummaries": self.executions}

    def list_pipeline_execution_steps(self, PipelineExecutionArn, **_):
        self._call()
        return {"PipelineExecutionSteps": self.steps[PipelineExecutionArn.rsplit("/", 1)[-1]]}

    def list_model_packages(self, **_):
        self._call()
        return {"ModelPackageSummaryList": self.packages}

    def describe_model_package(self, ModelPackageName):
        self._call()
        return next(p for p in self.packages if p["ModelPackageArn"] == ModelPackageName)

    def describe_endpoint(self, **_):
        self._call()
        if self.endpoint is None:
            raise error("ValidationException")
        return self.endpoint

    def get_object(self, Bucket, Key):
        self._call()
        if Key not in self.files:
            raise error("NoSuchKey")
        return {"Body": io.BytesIO(json.dumps(self.files[Key]).encode())}


@pytest.fixture
def aws():
    return FakeAws()


def reader_for(aws, clock=lambda: 0.0):
    return StatusReader(SETTINGS, aws, aws, clock=clock)


def test_a_finished_run_shows_every_step_its_data_and_its_result(aws):
    run = reader_for(aws).status()["runs"][2]
    assert run["id"] == "run1" and run["outcome"] == "registered" and run["seconds"] == 14 * 60
    assert [s["name"] for s in run["steps"]] == ["PrepareData", "TrainModel", "EvaluateModel", "QualityGate", "RegisterModel"]
    assert [s["status"] for s in run["steps"]] == ["Succeeded"] * 5
    assert run["steps"][1]["seconds"] == 240
    assert run["data"]["through"] == "Nov 2010" and run["data"]["drift"]["euribor3m"] == 9.8
    assert run["evaluation"]["challenger"]["auc"] == 0.81


def test_a_run_the_gate_refused_is_told_apart_from_a_crash(aws):
    refused = reader_for(aws).status()["runs"][1]
    assert refused["outcome"] == "gate_refused"
    assert [s["status"] for s in refused["steps"]][3:] == ["Failed", "Skipped"]  # the gate is where it stopped
    assert refused["steps"][-1] == {"name": "RegisterModel", "status": "Skipped", "seconds": None}
    aws.steps["run2"] = [step("PrepareData", status="Failed")]
    crashed = reader_for(aws).status()["runs"][1]
    assert crashed["outcome"] == "failed"
    assert [s["status"] for s in crashed["steps"]] == ["Failed", "Skipped", "Skipped", "Skipped", "Skipped"]


def test_a_run_in_progress_shows_what_is_running_and_what_waits(aws):
    run = reader_for(aws).status()["runs"][0]
    assert run["outcome"] == "running" and run["seconds"] is None
    assert [s["status"] for s in run["steps"]] == ["Succeeded", "Executing", "Waiting", "Waiting", "Waiting"]
    assert run["evaluation"] is None


def test_versions_carry_their_metrics_and_the_endpoint_names_the_one_in_production(aws):
    status = reader_for(aws).status()
    assert status["versions"] == [{
        "version": 2, "status": "Approved", "created": at(12).isoformat(), "commit": "abc123", "run": "run1",
        "auc": 0.81, "reach": 0.66,
    }]
    assert status["endpoint"] == {"status": "InService", "version": 2, "updated": at(60).isoformat()}


def test_before_the_first_run_everything_is_empty_not_an_error(aws):
    aws.pipeline_exists, aws.packages, aws.endpoint = False, [], None
    assert reader_for(aws).status() == {"available": True, "runs": [], "versions": [], "endpoint": None}


def test_answers_are_reused_for_a_minute_and_finished_reports_for_good(aws):
    now = [0.0]
    reader = reader_for(aws, clock=lambda: now[0])
    reader.status()
    first = aws.calls
    reader.status()
    assert aws.calls == first  # served from memory
    now[0] = 61
    reader.status()
    refresh = aws.calls - first
    assert 0 < refresh < first  # run reports were not fetched again


def test_aws_errors_never_reach_the_visitor(aws):
    aws.fail_with = error("AccessDeniedException")
    client = create_app(reader_for(aws)).test_client()
    body = client.get("/api/status").get_json()
    assert body["connected"] is True and body["available"] is False
    assert "secret-detail" not in json.dumps(body)


def test_without_aws_access_the_page_says_it_is_not_connected():
    client = create_app().test_client()
    assert client.get("/api/status").get_json()["connected"] is False
    assert client.post("/api/predict", json=SMOKE_TEST[0]).status_code == 503


# --- predictions ---------------------------------------------------------------------


class FakeRuntime:
    def __init__(self, fail_with=None):
        self.requests, self.fail_with = [], fail_with

    def invoke_endpoint(self, **arguments):
        self.requests.append(arguments)
        if self.fail_with:
            raise self.fail_with
        body = {"predictions": [{"probability": 0.42, "will_subscribe": False}], "threshold": 0.73}
        return {"Body": io.BytesIO(json.dumps(body).encode())}


def test_a_customer_is_sent_to_the_endpoint_and_the_answer_returned():
    runtime = FakeRuntime()
    client = create_app(runtime=runtime, endpoint_name="mlops-bank").test_client()
    response = client.post("/api/predict", json=SMOKE_TEST[0])
    assert response.get_json() == {"probability": 0.42, "will_subscribe": False, "threshold": 0.73}
    sent = json.loads(runtime.requests[0]["Body"])
    assert sent == {"instances": [SMOKE_TEST[0]]} and runtime.requests[0]["EndpointName"] == "mlops-bank"


@pytest.mark.parametrize(
    "change, message",
    [({"age": 12}, "Age must be"), ({"job": 7}, "'job' is missing"), ({"euribor3m": "low"}, "'euribor3m' is missing"),
     ({"age": float("nan")}, "'age' is missing"), ({"month": "x" * 50}, "'month' is missing")],
)
def test_bad_customers_are_refused_before_reaching_the_endpoint(change, message):
    with pytest.raises(ValueError, match=message):
        clean_customer({**SMOKE_TEST[0], **change})


def test_extra_fields_are_dropped():
    assert "note" not in clean_customer({**SMOKE_TEST[0], "note": "ignore me"})


@pytest.mark.parametrize("code, status", [("ValidationError", 503), ("ModelNotReadyException", 503), ("ModelError", 502)])
def test_endpoint_failures_become_plain_messages(code, status):
    client = create_app(runtime=FakeRuntime(error(code)), endpoint_name="x").test_client()
    response = client.post("/api/predict", json=SMOKE_TEST[0])
    assert response.status_code == status and "secret-detail" not in response.get_json()["error"]


def test_the_endpoint_is_asked_at_most_twenty_times_a_day():
    assert PREDICTIONS_PER_DAY == 20
    runtime = FakeRuntime()
    client = create_app(runtime=runtime, endpoint_name="x").test_client()
    # each request from its own address, so the per-visitor limit stays out of the way
    statuses = [
        client.post("/api/predict", json=SMOKE_TEST[0], environ_base={"REMOTE_ADDR": f"10.0.0.{n}"}).status_code
        for n in range(1, 24)
    ]
    assert statuses == [200] * 20 + [429] * 3
    assert len(runtime.requests) == 20
    assert client.get("/api/health").get_json()["predictions_left_today"] == 0
    refused = client.post("/api/predict", json=SMOKE_TEST[0], environ_base={"REMOTE_ADDR": "10.0.1.1"})
    assert "20 predictions a day" in refused.get_json()["error"]


def test_requests_that_never_reach_the_endpoint_do_not_use_the_daily_allowance():
    cap = DailyCap(20)
    client = create_app(runtime=FakeRuntime(), endpoint_name="x", daily_cap=cap).test_client()
    assert client.post("/api/predict", json={"age": 30}).status_code == 400
    for _ in range(8):  # the same visitor: the hourly limit of 5 stops the last three
        client.post("/api/predict", json=SMOKE_TEST[0])
    assert cap.left() == 15


def test_the_daily_count_starts_again_on_a_new_day():
    day = ["2026-12-02"]
    cap = DailyCap(2, today=lambda: day[0])
    assert [cap.take(), cap.take(), cap.take()] == [True, True, False]
    day[0] = "2026-12-03"
    assert cap.left() == 2 and cap.take()


def test_the_daily_count_survives_a_restart(tmp_path):
    today = lambda: "2026-12-02"  # noqa: E731
    first = DailyCap(3, tmp_path, today)
    assert first.take() and first.take()
    restarted = DailyCap(3, tmp_path, today)
    assert restarted.left() == 1
    assert [restarted.take(), restarted.take()] == [True, False]
    # a damaged file doesn't stop the page: counting starts from zero
    (tmp_path / "predictions-today.json").write_text("not json")
    assert DailyCap(3, tmp_path, today).left() == 3


def test_predictions_are_rate_limited():
    limiter = RateLimiter(2, 60, clock=lambda: 0.0)
    assert [limiter.allow("a"), limiter.allow("a"), limiter.allow("a"), limiter.allow("b")] == [True, True, False, True]
