"""Approves a model version and puts it behind the endpoint.

    python -m pipeline.deploy [--version N]

Without --version it takes the newest version in the registry. In order:
marks the version Approved, points the serverless endpoint at it, waits until
the endpoint is in service, and sends test requests. If the new version fails
its test, the endpoint is put back on the previous version and the new one is
marked Rejected.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from botocore.exceptions import ClientError

from .aws import connect, read_json, summary
from .settings import SERVERLESS_ENVIRONMENT, Settings

MEMORY_MB = 2048
MAX_CONCURRENCY = 2

# Two customers the model should rank far apart: a first-time contact in May 2008,
# and a student who said yes to an earlier campaign, called in late 2010.
SMOKE_TEST = [
    {"age": 41, "job": "blue-collar", "marital": "married", "education": "basic.9y", "default": "unknown",
     "housing": "yes", "loan": "no", "contact": "telephone", "month": "may", "day_of_week": "mon", "campaign": 4,
     "pdays": 999, "previous": 0, "poutcome": "nonexistent", "emp.var.rate": 1.1, "cons.price.idx": 93.994,
     "cons.conf.idx": -36.4, "euribor3m": 4.857, "nr.employed": 5191.0},
    {"age": 24, "job": "student", "marital": "single", "education": "university.degree", "default": "no",
     "housing": "no", "loan": "no", "contact": "cellular", "month": "oct", "day_of_week": "thu", "campaign": 1,
     "pdays": 3, "previous": 2, "poutcome": "success", "emp.var.rate": -1.1, "cons.price.idx": 94.601,
     "cons.conf.idx": -49.5, "euribor3m": 1.0, "nr.employed": 4963.6},
]


def pick_version(sagemaker, settings: Settings, version: int | None) -> dict:
    packages = sagemaker.list_model_packages(
        ModelPackageGroupName=settings.model_group, SortBy="CreationTime", SortOrder="Descending", MaxResults=100
    )["ModelPackageSummaryList"]
    if not packages:
        raise SystemExit("The registry has no model versions yet. Run the pipeline first.")
    if version is None:
        return packages[0]
    for package in packages:
        if package["ModelPackageVersion"] == version:
            return package
    raise SystemExit(f"Version {version} is not in the registry.")


def current_config(sagemaker, endpoint: str) -> str | None:
    try:
        return sagemaker.describe_endpoint(EndpointName=endpoint)["EndpointConfigName"]
    except ClientError as error:
        if error.response["Error"]["Code"] == "ValidationException":
            return None  # the endpoint does not exist yet
        raise


def clear_failed(sagemaker, endpoint: str) -> bool:
    """Deletes the endpoint if it is in the Failed state, and says whether it did.

    An endpoint that failed to start can't be updated; AWS only lets it be
    deleted. Without this, one failed first deployment would block every later one.
    """
    try:
        if sagemaker.describe_endpoint(EndpointName=endpoint)["EndpointStatus"] != "Failed":
            return False
    except ClientError as error:
        if error.response["Error"]["Code"] == "ValidationException":
            return False  # there is no endpoint
        raise
    sagemaker.delete_endpoint(EndpointName=endpoint)
    while current_config(sagemaker, endpoint) is not None:
        time.sleep(5)
    return True


def create_config(sagemaker, settings: Settings, package: dict) -> str:
    """Creates the model and endpoint configuration for one registry version. Safe to repeat."""
    name = f"{settings.endpoint_name}-v{package['ModelPackageVersion']}-{int(time.time())}"
    container = package["InferenceSpecification"]["Containers"][0]
    sagemaker.create_model(
        ModelName=name,
        ExecutionRoleArn=settings.execution_role_arn,
        PrimaryContainer={
            "Image": container["Image"],
            "ModelDataUrl": container["ModelDataUrl"],
            # Added here as well as at registration, so versions registered before
            # these settings existed can still be deployed.
            "Environment": {**container.get("Environment", {}), **SERVERLESS_ENVIRONMENT},
        },
    )
    sagemaker.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": name,
                # Serverless: no charge while idle, and at most this many requests at once.
                "ServerlessConfig": {"MemorySizeInMB": MEMORY_MB, "MaxConcurrency": MAX_CONCURRENCY},
            }
        ],
    )
    return name


def point_endpoint_at(sagemaker, endpoint: str, config: str) -> None:
    if current_config(sagemaker, endpoint) is None:
        sagemaker.create_endpoint(EndpointName=endpoint, EndpointConfigName=config)
    else:
        sagemaker.update_endpoint(EndpointName=endpoint, EndpointConfigName=config)
    while True:
        description = sagemaker.describe_endpoint(EndpointName=endpoint)
        status = description["EndpointStatus"]
        if status == "InService":
            return
        if status in {"Failed", "OutOfService"}:
            raise RuntimeError(f"The endpoint did not start: {description.get('FailureReason', status)}")
        time.sleep(15)


def smoke_test(runtime, endpoint: str, attempts: int = 4) -> list[float]:
    """Sends two known customers and checks the answer makes sense. Returns their scores."""
    problem = None
    for _ in range(attempts):
        try:
            response = runtime.invoke_endpoint(
                EndpointName=endpoint,
                ContentType="application/json",
                Accept="application/json",
                Body=json.dumps({"instances": SMOKE_TEST}),
            )
            scores = [prediction["probability"] for prediction in json.loads(response["Body"].read())["predictions"]]
        except (ClientError, KeyError, ValueError) as error:
            problem = error  # a cold endpoint can refuse the first request or two
            time.sleep(15)
            continue
        if len(scores) != 2 or not all(0 <= score <= 1 for score in scores):
            raise RuntimeError(f"The endpoint returned unusable scores: {scores}")
        if scores[1] <= scores[0]:
            raise RuntimeError(f"The likely customer scored {scores[1]}, not above the unlikely one at {scores[0]}")
        return scores
    raise RuntimeError(f"The endpoint did not answer the test request: {problem}")


def remove_old(sagemaker, settings: Settings, keep: set[str]) -> None:
    """Deletes endpoint configurations and models that are no longer needed."""
    prefix = f"{settings.endpoint_name}-v"
    for config in sagemaker.list_endpoint_configs(NameContains=prefix, MaxResults=100)["EndpointConfigs"]:
        name = config["EndpointConfigName"]
        if name not in keep:
            sagemaker.delete_endpoint_config(EndpointConfigName=name)
    for model in sagemaker.list_models(NameContains=prefix, MaxResults=100)["Models"]:
        if model["ModelName"] not in keep:
            sagemaker.delete_model(ModelName=model["ModelName"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, help="Registry version to deploy; the newest if left out")
    args = parser.parse_args()

    session, settings = connect()
    sagemaker, runtime, s3 = (session.client(name) for name in ("sagemaker", "sagemaker-runtime", "s3"))

    chosen = pick_version(sagemaker, settings, args.version)
    arn, version = chosen["ModelPackageArn"], chosen["ModelPackageVersion"]
    package = sagemaker.describe_model_package(ModelPackageName=arn)
    summary(f"### Deploying model version {version}")
    try:
        evaluation = read_json(s3, package["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"])
        summary(f"- Test AUC {evaluation['challenger']['auc']}, gate {evaluation['gate']}")
    except (ClientError, KeyError):
        pass

    if clear_failed(sagemaker, settings.endpoint_name):
        summary("- Removed the endpoint an earlier failed deployment left behind.")
    previous = current_config(sagemaker, settings.endpoint_name)
    sagemaker.update_model_package(
        ModelPackageArn=arn, ModelApprovalStatus="Approved", ApprovalDescription="Approved through the Deploy workflow"
    )
    config = create_config(sagemaker, settings, package)
    try:
        point_endpoint_at(sagemaker, settings.endpoint_name, config)
        scores = smoke_test(runtime, settings.endpoint_name)
    except RuntimeError as error:
        summary(f"- **Failed:** {error}")
        sagemaker.update_model_package(
            ModelPackageArn=arn, ModelApprovalStatus="Rejected", ApprovalDescription=f"Failed deployment: {error}"[:1024]
        )
        if previous:
            summary(f"- Rolling back to `{previous}`")
            point_endpoint_at(sagemaker, settings.endpoint_name, previous)
        else:
            # A first deployment has nothing to roll back to. Don't leave the broken endpoint lying around.
            clear_failed(sagemaker, settings.endpoint_name)
        return 1

    summary(f"- Endpoint `{settings.endpoint_name}` is in service on version {version}.")
    summary(f"- Test customers scored {scores[0]} (unlikely) and {scores[1]} (likely).")
    # Keep the previous configuration around so a rollback stays one step away.
    remove_old(sagemaker, settings, keep={config, previous} - {None})
    return 0


if __name__ == "__main__":
    sys.exit(main())
