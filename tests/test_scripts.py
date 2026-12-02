"""Tests of the scripts that drive AWS, with a small fake standing in for SageMaker."""

import io
import json

import pytest
from botocore.exceptions import ClientError

from pipeline import deploy, run
from pipeline.aws import code_version, serving_archive
from pipeline.settings import Settings

SETTINGS = Settings(account="123456789012")


def error(code, message=""):
    return ClientError({"Error": {"Code": code, "Message": message}}, "Operation")


class FakeSageMaker:
    """Remembers what was asked of it, and behaves like the few APIs the scripts use."""

    def __init__(self, packages=(), endpoint_config=None, pipeline_exists=False, start_fails_for=()):
        self.packages = list(packages)
        self.endpoint_config = endpoint_config
        self.pipeline_exists = pipeline_exists
        self.start_fails_for = set(start_fails_for)
        self.configs, self.models, self.calls = [], [], []

    # registry
    def list_model_packages(self, ModelApprovalStatus=None, **_):
        chosen = [p for p in self.packages if ModelApprovalStatus in (None, p["ModelApprovalStatus"])]
        return {"ModelPackageSummaryList": sorted(chosen, key=lambda p: -p["ModelPackageVersion"])}

    def describe_model_package(self, ModelPackageName):
        return next(p for p in self.packages if p["ModelPackageArn"] == ModelPackageName)

    def update_model_package(self, ModelPackageArn, ModelApprovalStatus, **_):
        self.describe_model_package(ModelPackageArn)["ModelApprovalStatus"] = ModelApprovalStatus

    # pipeline
    def describe_pipeline(self, PipelineName):
        if not self.pipeline_exists:
            raise error("ResourceNotFound")
        return {}

    def create_pipeline(self, **arguments):
        self.calls.append(("create_pipeline", arguments))

    def update_pipeline(self, **arguments):
        self.calls.append(("update_pipeline", arguments))

    # endpoint
    def describe_endpoint(self, EndpointName):
        if self.endpoint_config is None:
            raise error("ValidationException", "Could not find endpoint")
        failed = self.endpoint_config in self.start_fails_for
        return {
            "EndpointConfigName": self.endpoint_config,
            "EndpointStatus": "Failed" if failed else "InService",
            "FailureReason": "the container did not start" if failed else None,
        }

    def create_model(self, ModelName, **arguments):
        self.models.append(ModelName)
        self.model_arguments = arguments

    def create_endpoint_config(self, EndpointConfigName, **arguments):
        self.configs.append(EndpointConfigName)
        self.calls.append(("create_endpoint_config", arguments))

    def create_endpoint(self, EndpointName, EndpointConfigName):
        self.endpoint_config = EndpointConfigName

    update_endpoint = create_endpoint

    def delete_endpoint(self, EndpointName):
        self.calls.append(("delete_endpoint", EndpointName))
        self.endpoint_config = None

    def list_endpoint_configs(self, **_):
        return {"EndpointConfigs": [{"EndpointConfigName": name} for name in self.configs]}

    def list_models(self, **_):
        return {"Models": [{"ModelName": name} for name in self.models]}

    def delete_endpoint_config(self, EndpointConfigName):
        self.configs.remove(EndpointConfigName)

    def delete_model(self, ModelName):
        self.models.remove(ModelName)


class FakeRuntime:
    def __init__(self, scores):
        self.scores = scores

    def invoke_endpoint(self, **_):
        body = {"predictions": [{"probability": score} for score in self.scores]}
        return {"Body": io.BytesIO(json.dumps(body).encode())}


def package(version, status="PendingManualApproval"):
    return {
        "ModelPackageArn": f"arn:package/{version}",
        "ModelPackageVersion": version,
        "ModelApprovalStatus": status,
        "InferenceSpecification": {
            "Containers": [{"Image": "image", "ModelDataUrl": f"s3://bucket/model-{version}.tar.gz", "Environment": {"A": "b"}}]
        },
    }


# --- pipeline.run -------------------------------------------------------------------


def test_first_run_has_no_champion():
    assert run.champion_url(FakeSageMaker(), SETTINGS) == SETTINGS.s3("champion", "none")


def test_champion_is_the_newest_approved_model():
    registry = FakeSageMaker([package(1, "Approved"), package(2, "Approved"), package(3)])
    assert run.champion_url(registry, SETTINGS) == "s3://bucket/model-2.tar.gz"


@pytest.mark.parametrize("exists, expected", [(False, "create_pipeline"), (True, "update_pipeline")])
def test_pipeline_is_created_once_and_updated_after(exists, expected):
    sagemaker = FakeSageMaker(pipeline_exists=exists)
    run.upsert(sagemaker, SETTINGS)
    (call, arguments), = sagemaker.calls
    assert call == expected
    assert json.loads(arguments["PipelineDefinition"])["Steps"][0]["Name"] == "PrepareData"
    assert arguments["RoleArn"] == SETTINGS.execution_role_arn


def test_code_version_changes_only_when_the_code_does(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    first = code_version(tmp_path)
    assert code_version(tmp_path) == first
    (tmp_path / "a.py").write_text("x = 2\n")
    assert code_version(tmp_path) != first


def test_serving_archive_holds_the_inference_script():
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(serving_archive())) as tar:
        assert tar.getnames() == ["inference.py"]


# --- pipeline.deploy -----------------------------------------------------------------


def test_newest_version_is_picked_unless_one_is_named():
    registry = FakeSageMaker([package(1), package(2)])
    assert deploy.pick_version(registry, SETTINGS, None)["ModelPackageVersion"] == 2
    assert deploy.pick_version(registry, SETTINGS, 1)["ModelPackageVersion"] == 1
    with pytest.raises(SystemExit, match="not in the registry"):
        deploy.pick_version(registry, SETTINGS, 9)
    with pytest.raises(SystemExit, match="no model versions"):
        deploy.pick_version(FakeSageMaker(), SETTINGS, None)


def test_endpoint_is_created_serverless_from_the_registered_model():
    sagemaker = FakeSageMaker([package(1)])
    config = deploy.create_config(sagemaker, SETTINGS, package(1))
    deploy.point_endpoint_at(sagemaker, SETTINGS.endpoint_name, config)
    assert sagemaker.endpoint_config == config and config.startswith("mlops-bank-v1-")
    variant = sagemaker.calls[0][1]["ProductionVariants"][0]
    assert variant["ServerlessConfig"] == {"MemorySizeInMB": 2048, "MaxConcurrency": 2}


def test_smoke_test_accepts_sensible_scores_and_rejects_others():
    assert deploy.smoke_test(FakeRuntime([0.05, 0.8]), "endpoint") == [0.05, 0.8]
    with pytest.raises(RuntimeError, match="not above"):
        deploy.smoke_test(FakeRuntime([0.8, 0.05]), "endpoint")
    with pytest.raises(RuntimeError, match="unusable"):
        deploy.smoke_test(FakeRuntime([0.5, 1.7]), "endpoint")


def test_a_failed_start_is_reported_with_the_reason():
    sagemaker = FakeSageMaker(endpoint_config="old", start_fails_for={"new"})
    with pytest.raises(RuntimeError, match="the container did not start"):
        deploy.point_endpoint_at(sagemaker, "endpoint", "new")


def test_the_container_is_told_where_it_may_install_the_serving_code():
    """On a serverless endpoint the container isn't root and can't install into its own Python environment."""
    sagemaker = FakeSageMaker([package(1)])
    deploy.create_config(sagemaker, SETTINGS, package(1))
    environment = sagemaker.model_arguments["PrimaryContainer"]["Environment"]
    # what the version was registered with is kept, and the two settings are added even for older versions
    assert environment["A"] == "b"
    assert environment["PIP_TARGET"] == environment["PYTHONPATH"] == "/home/model-server/tmp"


def test_an_endpoint_that_failed_to_start_is_deleted_so_the_next_deployment_can_create_one():
    broken = FakeSageMaker(endpoint_config="bad", start_fails_for={"bad"})
    assert deploy.clear_failed(broken, "endpoint") is True
    assert ("delete_endpoint", "endpoint") in broken.calls and deploy.current_config(broken, "endpoint") is None
    # a healthy endpoint, and no endpoint at all, are left alone
    healthy = FakeSageMaker(endpoint_config="good")
    assert deploy.clear_failed(healthy, "endpoint") is False and healthy.endpoint_config == "good"
    assert deploy.clear_failed(FakeSageMaker(), "endpoint") is False


def test_old_configurations_are_removed_but_the_previous_one_is_kept():
    sagemaker = FakeSageMaker()
    sagemaker.configs = sagemaker.models = ["mlops-bank-v1-1", "mlops-bank-v2-2", "mlops-bank-v3-3"]
    sagemaker.models = list(sagemaker.configs)
    deploy.remove_old(sagemaker, SETTINGS, keep={"mlops-bank-v2-2", "mlops-bank-v3-3"})
    assert sagemaker.configs == sagemaker.models == ["mlops-bank-v2-2", "mlops-bank-v3-3"]
