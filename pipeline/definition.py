"""Builds the SageMaker pipeline definition.

The definition is the JSON document SageMaker Pipelines runs. It is written
here directly, without the SageMaker SDK: each step's "Arguments" is the same
request the matching API takes (CreateProcessingJob, CreateTrainingJob,
CreateModelPackage), and values that are only known at run time are written as
small expressions:

    {"Get": "Parameters.MinAuc"}                 a pipeline parameter
    {"Get": "Steps.TrainModel.ModelArtifacts..."} an output of an earlier step
    {"Std:Join": {...}}                           strings joined at run time
    {"Std:JsonGet": {...}}                        a value read from a step's JSON output

Steps:  PrepareData -> TrainModel -> EvaluateModel -> QualityGate -> RegisterModel
                                                                 \\-> GateFailed
"""

from __future__ import annotations

from .settings import Settings

CODE_DIR = "/opt/ml/processing/input/code"


def param(name: str) -> dict:
    return {"Get": f"Parameters.{name}"}


def join(*values, on: str = "/") -> dict:
    return {"Std:Join": {"On": on, "Values": list(values)}}


def json_get(step: str, property_file: str, path: str) -> dict:
    return {"Std:JsonGet": {"PropertyFile": {"Get": f"Steps.{step}.PropertyFiles.{property_file}"}, "Path": path}}


def processing_output(step: str, name: str) -> dict:
    return {"Get": f"Steps.{step}.ProcessingOutputConfig.Outputs['{name}'].S3Output.S3Uri"}


def build(settings: Settings) -> dict:
    """Returns the pipeline definition as a dictionary ready for json.dumps."""
    # Everything a run writes goes under runs/<execution id>/, so a run can be traced afterwards.
    run_url = lambda *parts: join(settings.s3("runs"), {"Get": "Execution.PipelineExecutionId"}, *parts)  # noqa: E731
    model_url = {"Get": "Steps.TrainModel.ModelArtifacts.S3ModelArtifacts"}

    def s3_input(name: str, uri, local_path: str) -> dict:
        return {
            "InputName": name,
            "AppManaged": False,
            "S3Input": {
                "S3Uri": uri,
                "LocalPath": local_path,
                "S3DataType": "S3Prefix",
                "S3InputMode": "File",
                "S3DataDistributionType": "FullyReplicated",
                "S3CompressionType": "None",
            },
        }

    def s3_output(name: str, uri, local_path: str) -> dict:
        return {
            "OutputName": name,
            "AppManaged": False,
            "S3Output": {"S3Uri": uri, "LocalPath": local_path, "S3UploadMode": "EndOfJob"},
        }

    def processing(script: str, arguments: list, inputs: list, outputs: list) -> dict:
        return {
            "ProcessingResources": {
                "ClusterConfig": {"InstanceType": param("ProcessingInstanceType"), "InstanceCount": 1, "VolumeSizeInGB": 10}
            },
            "AppSpecification": {
                "ImageUri": settings.image,
                "ContainerEntrypoint": ["python3", f"{CODE_DIR}/{script}"],
                # The API rejects an empty argument list, so the key is left out when there are none.
                **({"ContainerArguments": arguments} if arguments else {}),
            },
            "RoleArn": settings.execution_role_arn,
            "ProcessingInputs": [*inputs, s3_input("code", param("CodeUrl"), CODE_DIR)],
            "ProcessingOutputConfig": {"Outputs": outputs},
            "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
        }

    prepare = {
        "Name": "PrepareData",
        "Type": "Processing",
        "Arguments": processing(
            "prepare.py",
            ["--data-through", param("DataThroughPeriod")],
            [s3_input("data", param("InputDataUrl"), "/opt/ml/processing/input/data")],
            [
                s3_output(name, run_url("prepare", name), f"/opt/ml/processing/output/{name}")
                for name in ("train", "validation", "test", "report")
            ],
        ),
        "PropertyFiles": [{"PropertyFileName": "DataReport", "OutputName": "report", "FilePath": "data_report.json"}],
    }

    def channel(name: str, uri, content_type: str | None = "text/csv") -> dict:
        source = {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated"}}
        config = {"ChannelName": name, "DataSource": source}
        if content_type:
            config["ContentType"] = content_type
        return config

    train = {
        "Name": "TrainModel",
        "Type": "Training",
        "Arguments": {
            "AlgorithmSpecification": {
                "TrainingImage": settings.image,
                "TrainingInputMode": "File",
                # The training script arrives as an input channel and is run directly.
                "ContainerEntrypoint": ["python3", "/opt/ml/input/data/code/train.py"],
                "ContainerArguments": [
                    "--learning-rate", param("LearningRate"),
                    "--max-iter", param("MaxIterations"),
                    "--max-depth", param("MaxDepth"),
                ],
                "MetricDefinitions": [
                    {"Name": "validation:auc", "Regex": "validation_auc=([0-9\\.]+)"},
                    {"Name": "validation:average_precision", "Regex": "validation_average_precision=([0-9\\.]+)"},
                ],
            },
            "RoleArn": settings.execution_role_arn,
            "InputDataConfig": [
                channel("train", processing_output("PrepareData", "train")),
                channel("validation", processing_output("PrepareData", "validation")),
                channel("code", param("CodeUrl"), content_type=None),
            ],
            "OutputDataConfig": {"S3OutputPath": run_url("train")},
            "ResourceConfig": {"InstanceType": param("TrainingInstanceType"), "InstanceCount": 1, "VolumeSizeInGB": 10},
            "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
        },
    }

    evaluate = {
        "Name": "EvaluateModel",
        "Type": "Processing",
        "Arguments": processing(
            "evaluate.py",
            [],
            [
                s3_input("model", model_url, "/opt/ml/processing/model"),
                # The production model, or a placeholder folder when there is none yet.
                s3_input("champion", param("ChampionModelUrl"), "/opt/ml/processing/champion"),
                s3_input("test", processing_output("PrepareData", "test"), "/opt/ml/processing/test"),
            ],
            [s3_output("evaluation", run_url("evaluation"), "/opt/ml/processing/evaluation")],
        ),
        "PropertyFiles": [
            {"PropertyFileName": "EvaluationReport", "OutputName": "evaluation", "FilePath": "evaluation.json"}
        ],
    }

    register = {
        "Name": "RegisterModel",
        "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": settings.model_group,
            "ModelPackageDescription": "Predicts whether a bank customer accepts a term deposit offer",
            "ModelApprovalStatus": param("ModelApprovalStatus"),
            "InferenceSpecification": {
                "Containers": [
                    {
                        "Image": settings.image,
                        "ModelDataUrl": model_url,
                        "Environment": {
                            "SAGEMAKER_PROGRAM": "inference.py",
                            "SAGEMAKER_SUBMIT_DIRECTORY": join(param("CodeUrl"), "sourcedir.tar.gz"),
                            "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                            "SAGEMAKER_REGION": settings.region,
                        },
                    }
                ],
                "SupportedContentTypes": ["application/json"],
                "SupportedResponseMIMETypes": ["application/json"],
                "SupportedRealtimeInferenceInstanceTypes": [settings.instance_type],
                "SupportedTransformInstanceTypes": [settings.instance_type],
            },
            "ModelMetrics": {
                "ModelQuality": {
                    "Statistics": {
                        "ContentType": "application/json",
                        "S3Uri": join(processing_output("EvaluateModel", "evaluation"), "evaluation.json"),
                    }
                }
            },
            "CustomerMetadataProperties": {
                "git_commit": param("GitCommit"),
                "data_through_period": param("DataThroughPeriod"),
                "pipeline_execution": {"Get": "Execution.PipelineExecutionId"},
            },
        },
    }

    gate = {
        "Name": "QualityGate",
        "Type": "Condition",
        "DependsOn": ["EvaluateModel"],
        "Arguments": {
            # Both must hold: good enough in absolute terms, and not worse than production.
            "Conditions": [
                {
                    "Type": "GreaterThanOrEqualTo",
                    "LeftValue": json_get("EvaluateModel", "EvaluationReport", "gate.auc"),
                    "RightValue": param("MinAuc"),
                },
                {
                    "Type": "GreaterThanOrEqualTo",
                    "LeftValue": json_get("EvaluateModel", "EvaluationReport", "gate.auc_margin_over_champion"),
                    "RightValue": param("MinAucMargin"),
                },
            ],
            "IfSteps": [register],
            "ElseSteps": [
                {
                    "Name": "GateFailed",
                    "Type": "Fail",
                    "Arguments": {
                        # The measured values are in the run's evaluation.json.
                        "ErrorMessage": join(
                            "The new model did not pass the quality gate. Required test AUC:",
                            param("MinAuc"),
                            "and margin over the production model:",
                            param("MinAucMargin"),
                            on=" ",
                        )
                    },
                }
            ],
        },
    }

    def parameter(name: str, kind: str, default) -> dict:
        return {"Name": name, "Type": kind, "DefaultValue": default}

    return {
        "Version": "2020-12-01",
        "Metadata": {},
        "Parameters": [
            parameter("InputDataUrl", "String", settings.s3("data", "raw")),
            # Use only the first N months of data, to replay the past. "0" means all of it.
            parameter("DataThroughPeriod", "String", "0"),
            parameter("ChampionModelUrl", "String", settings.s3("champion", "none")),
            parameter("CodeUrl", "String", settings.s3("code", "unset")),
            parameter("GitCommit", "String", "unknown"),
            parameter("MinAuc", "Float", 0.75),
            parameter("MinAucMargin", "Float", -0.005),
            parameter("ModelApprovalStatus", "String", "PendingManualApproval"),
            parameter("LearningRate", "String", "0.06"),
            parameter("MaxIterations", "String", "300"),
            parameter("MaxDepth", "String", "6"),
            # Separate, because an AWS account's quotas for the two kinds of job are separate.
            parameter("ProcessingInstanceType", "String", settings.instance_type),
            parameter("TrainingInstanceType", "String", settings.instance_type),
        ],
        "Steps": [prepare, train, evaluate, gate],
    }
