"""Starts a run of the pipeline on SageMaker and waits for the result.

    python -m pipeline.run [--data-through N] [--no-wait]

In order: uploads the step code and (once) the dataset, creates or updates the
pipeline definition, looks up the model currently approved for production to
use as the champion, starts the run, and reports each step as it finishes.
Exits with an error if the run fails, including when the quality gate says no.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from botocore.exceptions import ClientError

from . import data
from .aws import connect, exists, read_json, summary, upload_code
from .definition import build
from .settings import Settings

RAW_KEY = f"data/raw/{data.FILE}"
PLACEHOLDER_KEY = "champion/none/README.txt"


def ensure_inputs(s3, settings: Settings) -> None:
    """Makes sure the dataset and the 'no champion yet' placeholder are in S3."""
    if not exists(s3, settings.bucket, RAW_KEY):
        print("Downloading the dataset from the UCI repository and copying it to S3...")
        with tempfile.TemporaryDirectory() as folder:
            s3.upload_file(str(data.fetch(Path(folder))), settings.bucket, RAW_KEY)
    if not exists(s3, settings.bucket, PLACEHOLDER_KEY):
        s3.put_object(Bucket=settings.bucket, Key=PLACEHOLDER_KEY, Body=b"No model has been approved yet.\n")


def champion_url(sagemaker, settings: Settings) -> str:
    """The model file of the newest approved model, or the placeholder folder if there is none."""
    approved = sagemaker.list_model_packages(
        ModelPackageGroupName=settings.model_group,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )["ModelPackageSummaryList"]
    if not approved:
        return settings.s3("champion", "none")
    package = sagemaker.describe_model_package(ModelPackageName=approved[0]["ModelPackageArn"])
    return package["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]


def upsert(sagemaker, settings: Settings) -> None:
    arguments = {
        "PipelineName": settings.pipeline_name,
        "PipelineDefinition": json.dumps(build(settings)),
        "PipelineDescription": "Validate data, train, evaluate against production, register if better",
        "RoleArn": settings.execution_role_arn,
    }
    try:
        sagemaker.describe_pipeline(PipelineName=settings.pipeline_name)
    except ClientError as error:
        if error.response["Error"]["Code"] != "ResourceNotFound":
            raise
        sagemaker.create_pipeline(**arguments)
    else:
        sagemaker.update_pipeline(**arguments)


def wait(sagemaker, execution_arn: str, poll_seconds: int = 20) -> str:
    """Prints each step's status as it changes and returns the run's final status."""
    seen: dict[str, str] = {}
    while True:
        status = sagemaker.describe_pipeline_execution(PipelineExecutionArn=execution_arn)["PipelineExecutionStatus"]
        steps = sagemaker.list_pipeline_execution_steps(PipelineExecutionArn=execution_arn, SortOrder="Ascending")
        for step in steps["PipelineExecutionSteps"]:
            name, state = step["StepName"], step["StepStatus"]
            if seen.get(name) != state:
                seen[name] = state
                reason = f" ({step['FailureReason']})" if step.get("FailureReason") else ""
                print(f"  {time.strftime('%H:%M:%S')}  {name}: {state}{reason}", flush=True)
        if status not in {"Executing", "Stopping"}:
            return status
        time.sleep(poll_seconds)


def report(s3, settings: Settings, execution_id: str) -> None:
    """Adds what the run found to the output."""
    for title, parts in (("Data", ("prepare", "report", "data_report.json")), ("Evaluation", ("evaluation", "evaluation.json"))):
        try:
            content = read_json(s3, settings.s3("runs", execution_id, *parts))
        except ClientError:
            continue
        if title == "Data":
            drifted = content["drift"]["features_over_0_25"]
            summary(f"- **Data:** {content['rows_used']:,} rows, {content['data_from']} to {content['data_through']['label']}. "
                    f"Features that moved a lot in the newest data: {', '.join(drifted) or 'none'}.")
        else:
            challenger, champion = content["challenger"], content["champion"]
            summary(f"- **New model:** test AUC {challenger['auc']}; calling the top 20% reaches "
                    f"{challenger['yes_reached_calling_top_20_percent']:.0%} of the customers who say yes.")
            summary(f"- **Production model on the same test data:** {'AUC ' + str(champion['auc']) if champion else 'none yet'}.")
            summary(f"- **Gate:** {content['gate']}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-through", default="0", help="Use only the first N months of data; 0 means all")
    parser.add_argument("--processing-instance", help="Instance type for the prepare and evaluate jobs")
    parser.add_argument("--training-instance", help="Instance type for the training job")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()

    session, settings = connect()
    s3, sagemaker = session.client("s3"), session.client("sagemaker")

    ensure_inputs(s3, settings)
    code_url = upload_code(s3, settings)
    upsert(sagemaker, settings)
    champion = champion_url(sagemaker, settings)

    parameters = {
        "CodeUrl": code_url,
        "ChampionModelUrl": champion,
        "DataThroughPeriod": str(args.data_through),
        "GitCommit": os.environ.get("GITHUB_SHA", "local")[:12],
    }
    if args.processing_instance:
        parameters["ProcessingInstanceType"] = args.processing_instance
    if args.training_instance:
        parameters["TrainingInstanceType"] = args.training_instance
    execution_arn = sagemaker.start_pipeline_execution(
        PipelineName=settings.pipeline_name,
        PipelineExecutionDescription=f"Data through period {args.data_through}",
        PipelineParameters=[{"Name": name, "Value": value} for name, value in parameters.items()],
    )["PipelineExecutionArn"]
    execution_id = execution_arn.rsplit("/", 1)[-1]
    summary(f"### Pipeline run `{execution_id}`")
    print("Champion:", "none yet" if champion.endswith("/none") else champion)
    if args.no_wait:
        return 0

    status = wait(sagemaker, execution_arn)
    report(s3, settings, execution_id)
    summary(f"- **Result:** {status}")
    if status == "Succeeded":
        summary("- A new model version is in the registry, waiting for approval. Run the Deploy workflow to ship it.")
    return 0 if status == "Succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
