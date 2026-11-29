"""Reads the state of the pipeline, the model registry and the endpoint from AWS.

Everything the status page shows comes from here. Answers are kept for a
minute, and the reports of finished runs for good, so a busy page costs a
handful of AWS calls a minute at most.
"""

from __future__ import annotations

import json
import re
import threading
import time

from botocore.exceptions import BotoCoreError, ClientError

from pipeline.settings import Settings

RUNS_SHOWN = 8
VERSIONS_SHOWN = 10
FRESH_SECONDS = 60
FINISHED = {"Succeeded", "Failed", "Stopped"}
STEP_ORDER = ["PrepareData", "TrainModel", "EvaluateModel", "QualityGate", "RegisterModel"]


def _iso(moment) -> str | None:
    return moment.isoformat() if moment else None


def _seconds(start, end) -> int | None:
    return max(0, round((end - start).total_seconds())) if start and end else None


class StatusReader:
    def __init__(self, settings: Settings, sagemaker, s3, clock=time.monotonic):
        self.settings = settings
        self._sagemaker = sagemaker
        self._s3 = s3
        self._clock = clock
        self._lock = threading.Lock()
        self._cached: tuple[float, dict] | None = None
        self._reports: dict[str, dict | None] = {}

    def status(self) -> dict:
        with self._lock:
            if self._cached and self._clock() - self._cached[0] < FRESH_SECONDS:
                return self._cached[1]
            try:
                runs = self._runs()
                answer = {
                    "available": True,
                    "runs": runs,
                    "versions": self._versions(),
                    "endpoint": self._endpoint(),
                }
            except (ClientError, BotoCoreError):
                # Never pass AWS error text on to visitors; it can name accounts and resources.
                answer = {"available": False, "runs": [], "versions": [], "endpoint": None}
            self._cached = (self._clock(), answer)
            return answer

    # --- pipeline runs -----------------------------------------------------------------

    def _runs(self) -> list[dict]:
        try:
            listed = self._sagemaker.list_pipeline_executions(
                PipelineName=self.settings.pipeline_name, SortOrder="Descending", MaxResults=RUNS_SHOWN
            )["PipelineExecutionSummaries"]
        except ClientError as error:
            if error.response["Error"]["Code"] == "ResourceNotFound":
                return []  # the pipeline has not been created yet
            raise
        return [self._run(summary) for summary in listed]

    def _run(self, summary: dict) -> dict:
        arn = summary["PipelineExecutionArn"]
        run_id = arn.rsplit("/", 1)[-1]
        status = summary["PipelineExecutionStatus"]
        finished = status in FINISHED
        listed = self._sagemaker.list_pipeline_execution_steps(PipelineExecutionArn=arn, SortOrder="Ascending")
        by_name = {step["StepName"]: step for step in listed["PipelineExecutionSteps"]}
        steps = []
        for name in STEP_ORDER:
            step = by_name.get(name)
            steps.append(
                {
                    "name": name,
                    # A step that never started was skipped: an earlier one failed, or the gate said no.
                    "status": step["StepStatus"] if step else ("Skipped" if finished else "Waiting"),
                    "seconds": _seconds(step.get("StartTime"), step.get("EndTime")) if step else None,
                }
            )
        gate_failed = "GateFailed" in by_name
        if gate_failed:
            # The condition step itself "succeeds" at deciding; what matters here is that it said no.
            for shown in steps:
                if shown["name"] == "QualityGate":
                    shown["status"] = "Failed"
        evaluation = self._report(run_id, finished, "evaluation", "evaluation.json")
        data = self._report(run_id, finished, "prepare", "report", "data_report.json")
        return {
            "id": run_id,
            "status": status,
            "started": _iso(summary.get("StartTime")),
            "seconds": _seconds(summary.get("StartTime"), summary.get("LastModifiedTime")) if finished else None,
            "steps": steps,
            "outcome": self._outcome(status, by_name, gate_failed),
            "data": data and {
                "rows": data.get("rows_used"),
                "from": data.get("data_from"),
                "through": (data.get("data_through") or {}).get("label"),
                "yes_rate": data.get("yes_rate"),
                "drift": (data.get("drift") or {}).get("by_feature"),
                "newest": (data.get("drift") or {}).get("newest"),
            },
            "evaluation": evaluation and {
                "challenger": evaluation.get("challenger"),
                "champion": evaluation.get("champion"),
                "gate": evaluation.get("gate"),
                "test_rows": evaluation.get("test_rows"),
            },
        }

    @staticmethod
    def _outcome(status: str, steps: dict, gate_failed: bool) -> str:
        """One of: running, registered, gate_refused, failed, stopped."""
        if status not in FINISHED:
            return "running"
        if status == "Succeeded":
            return "registered"
        if status == "Stopped":
            return "stopped"
        return "gate_refused" if gate_failed else "failed"

    def _report(self, run_id: str, finished: bool, *parts: str) -> dict | None:
        key = "/".join(["runs", run_id, *parts])
        if key in self._reports:
            return self._reports[key]
        try:
            body = self._s3.get_object(Bucket=self.settings.bucket, Key=key)["Body"].read()
            report = json.loads(body)
        except (ClientError, ValueError):
            report = None
        # A finished run's files never change, so its answer (even "no file") can be kept.
        if finished or report is not None:
            self._reports[key] = report
        return report

    # --- model registry ------------------------------------------------------------------

    def _versions(self) -> list[dict]:
        try:
            listed = self._sagemaker.list_model_packages(
                ModelPackageGroupName=self.settings.model_group,
                SortBy="CreationTime",
                SortOrder="Descending",
                MaxResults=VERSIONS_SHOWN,
            )["ModelPackageSummaryList"]
        except ClientError as error:
            if error.response["Error"]["Code"] in {"ResourceNotFound", "ValidationException"}:
                return []
            raise
        versions = []
        for summary in listed:
            package = self._sagemaker.describe_model_package(ModelPackageName=summary["ModelPackageArn"])
            metadata = package.get("CustomerMetadataProperties") or {}
            run_id = metadata.get("pipeline_execution")
            evaluation = self._report(run_id, True, "evaluation", "evaluation.json") if run_id else None
            versions.append(
                {
                    "version": summary["ModelPackageVersion"],
                    "status": summary["ModelApprovalStatus"],
                    "created": _iso(summary.get("CreationTime")),
                    "commit": metadata.get("git_commit"),
                    "run": run_id,
                    "auc": ((evaluation or {}).get("challenger") or {}).get("auc"),
                    "reach": ((evaluation or {}).get("challenger") or {}).get("yes_reached_calling_top_20_percent"),
                }
            )
        return versions

    # --- endpoint --------------------------------------------------------------------------

    def _endpoint(self) -> dict | None:
        try:
            endpoint = self._sagemaker.describe_endpoint(EndpointName=self.settings.endpoint_name)
        except ClientError as error:
            if error.response["Error"]["Code"] == "ValidationException":
                return None  # nothing has been deployed yet
            raise
        match = re.search(r"-v(\d+)-", endpoint.get("EndpointConfigName", ""))
        return {
            "status": endpoint["EndpointStatus"],
            "version": int(match.group(1)) if match else None,
            "updated": _iso(endpoint.get("LastModifiedTime")),
        }
