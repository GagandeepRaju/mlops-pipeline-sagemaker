"""Checks the pipeline definition without calling AWS.

Each step's arguments must be a valid request for the API that step calls. The
AWS SDK ships the description of every API, so the arguments can be checked
against it here, the way the SDK would check them before sending.
"""

import json

import boto3
import pytest
from botocore.validate import validate_parameters

from pipeline.definition import build
from pipeline.settings import Settings

SETTINGS = Settings(account="123456789012")
API = boto3.session.Session(region_name="us-west-2").client(
    "sagemaker", aws_access_key_id="test", aws_secret_access_key="test"
).meta.service_model


def resolved(value):
    """Replaces run-time expressions with example strings, as SageMaker would when it runs."""
    if isinstance(value, dict):
        if set(value) & {"Get", "Std:Join", "Std:JsonGet"}:
            return "s3://example/resolved-at-run-time"
        return {key: resolved(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolved(item) for item in value]
    return value


def steps(definition):
    """Every step, including the ones nested in the condition."""
    for step in definition["Steps"]:
        yield step
        if step["Type"] == "Condition":
            yield from step["Arguments"]["IfSteps"]
            yield from step["Arguments"]["ElseSteps"]


@pytest.fixture(scope="module")
def definition():
    return build(SETTINGS)


def test_definition_is_plain_json(definition):
    assert json.loads(json.dumps(definition)) == definition
    assert definition["Version"] == "2020-12-01"


@pytest.mark.parametrize(
    "step_name, operation, job_name",
    [
        ("PrepareData", "CreateProcessingJob", {"ProcessingJobName": "x"}),
        ("EvaluateModel", "CreateProcessingJob", {"ProcessingJobName": "x"}),
        ("TrainModel", "CreateProcessingJob", {"ProcessingJobName": "x"}),
        ("RegisterModel", "CreateModelPackage", {}),
    ],
)
def test_step_arguments_are_valid_api_requests(definition, step_name, operation, job_name):
    step = next(step for step in steps(definition) if step["Name"] == step_name)
    arguments = resolved(step["Arguments"])
    # Fields that take numbers or fixed choices can't hold the placeholder string.
    for path, example in {
        ("ProcessingResources", "ClusterConfig", "InstanceType"): "ml.t3.large",
        ("ModelApprovalStatus",): "PendingManualApproval",
    }.items():
        target = arguments
        for key in path[:-1]:
            target = target.get(key, {}) if isinstance(target, dict) else {}
        if isinstance(target, dict) and path[-1] in target:
            target[path[-1]] = example
    validate_parameters({**arguments, **job_name}, API.operation_model(operation).input_shape)


def test_every_reference_points_at_something_that_exists(definition):
    parameters = {parameter["Name"] for parameter in definition["Parameters"]}
    names = {step["Name"] for step in steps(definition)}
    outputs = {
        (step["Name"], output["OutputName"])
        for step in steps(definition)
        if step["Type"] == "Processing"
        for output in step["Arguments"]["ProcessingOutputConfig"]["Outputs"]
    }
    property_files = {
        (step["Name"], file["PropertyFileName"]) for step in steps(definition) for file in step.get("PropertyFiles", [])
    }

    def walk(value):
        if isinstance(value, dict):
            reference = value.get("Get")
            if isinstance(reference, str):
                kind, _, rest = reference.partition(".")
                if kind == "Parameters":
                    assert rest in parameters, reference
                elif kind == "Steps":
                    step, _, detail = rest.partition(".")
                    assert step in names, reference
                    if detail.startswith("ProcessingOutputConfig"):
                        assert (step, detail.split("'")[1]) in outputs, reference
                    if detail.startswith("PropertyFiles."):
                        assert (step, detail.split(".")[1]) in property_files, reference
                else:
                    assert kind == "Execution", reference
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(definition)


def test_property_files_are_written_by_their_step(definition):
    for step in steps(definition):
        declared = {o["OutputName"] for o in step.get("Arguments", {}).get("ProcessingOutputConfig", {}).get("Outputs", [])}
        for file in step.get("PropertyFiles", []):
            assert file["OutputName"] in declared


def test_gate_registers_only_when_both_conditions_hold(definition):
    gate = next(step for step in definition["Steps"] if step["Name"] == "QualityGate")
    assert [condition["Type"] for condition in gate["Arguments"]["Conditions"]] == ["GreaterThanOrEqualTo"] * 2
    assert [step["Type"] for step in gate["Arguments"]["IfSteps"]] == ["RegisterModel"]
    assert [step["Type"] for step in gate["Arguments"]["ElseSteps"]] == ["Fail"]


def test_new_models_wait_for_approval_by_default(definition):
    defaults = {parameter["Name"]: parameter["DefaultValue"] for parameter in definition["Parameters"]}
    assert defaults["ModelApprovalStatus"] == "PendingManualApproval"


def test_every_step_and_the_endpoint_use_one_container(definition):
    images = set()
    for step in steps(definition):
        arguments = step["Arguments"]
        images.add(arguments.get("AppSpecification", {}).get("ImageUri"))
        images.add(arguments.get("AlgorithmSpecification", {}).get("TrainingImage"))
        for container in arguments.get("InferenceSpecification", {}).get("Containers", []):
            images.add(container["Image"])
    assert images - {None} == {SETTINGS.image}


def test_no_step_needs_a_training_job(definition):
    """An AWS account's training-job quota is separate from its processing-job quota and often zero."""
    kinds = {step["Name"]: step["Type"] for step in steps(definition)}
    assert kinds["TrainModel"] == "Processing"
    assert "Training" not in kinds.values()
    assert "TrainingInstanceType" not in {parameter["Name"] for parameter in definition["Parameters"]}


def test_the_registered_model_is_the_archive_the_training_step_wrote(definition):
    train = next(step for step in steps(definition) if step["Name"] == "TrainModel")
    register = next(step for step in steps(definition) if step["Name"] == "RegisterModel")
    evaluate = next(step for step in steps(definition) if step["Name"] == "EvaluateModel")
    assert train["Arguments"]["AppSpecification"]["ContainerEntrypoint"][-1].endswith("/train.py")
    folder = {"Get": "Steps.TrainModel.ProcessingOutputConfig.Outputs['model'].S3Output.S3Uri"}
    container = register["Arguments"]["InferenceSpecification"]["Containers"][0]
    assert container["ModelDataUrl"] == {"Std:Join": {"On": "/", "Values": [folder, "model.tar.gz"]}}
    # The evaluation step is handed the same folder, so it tests the very file that gets registered.
    model_input = next(i for i in evaluate["Arguments"]["ProcessingInputs"] if i["InputName"] == "model")
    assert model_input["S3Input"]["S3Uri"] == folder


def test_jobs_default_to_an_instance_type_new_accounts_can_use(definition):
    defaults = {parameter["Name"]: parameter["DefaultValue"] for parameter in definition["Parameters"]}
    assert defaults["ProcessingInstanceType"] == "ml.t3.large"
    # Every job takes its instance type from that one parameter, so the workflow's form can change it.
    for step in steps(definition):
        if step["Type"] == "Processing":
            cluster = step["Arguments"]["ProcessingResources"]["ClusterConfig"]
            assert cluster["InstanceType"] == {"Get": "Parameters.ProcessingInstanceType"}


def test_registered_models_carry_the_settings_a_serverless_endpoint_needs(definition):
    register = next(step for step in steps(definition) if step["Name"] == "RegisterModel")
    environment = register["Arguments"]["InferenceSpecification"]["Containers"][0]["Environment"]
    assert environment["PIP_TARGET"] == environment["PYTHONPATH"] == "/home/model-server/tmp"
    assert environment["SAGEMAKER_PROGRAM"] == "inference.py"
