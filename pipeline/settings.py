"""Names and sizes of everything the pipeline uses on AWS."""

from __future__ import annotations

import os
from dataclasses import dataclass

PROJECT = "mlops-bank"

# AWS's account that hosts the prebuilt scikit-learn container, per region.
_SKLEARN_REGISTRY = {"us-west-2": "246618743249"}
_SKLEARN_TAG = "1.9-0-cpu-py3"


@dataclass(frozen=True)
class Settings:
    account: str
    region: str = "us-west-2"
    instance_type: str = "ml.m5.large"

    @property
    def bucket(self) -> str:
        return f"{PROJECT}-{self.account}-{self.region}"

    @property
    def pipeline_name(self) -> str:
        return f"{PROJECT}-pipeline"

    @property
    def model_group(self) -> str:
        return f"{PROJECT}-models"

    @property
    def endpoint_name(self) -> str:
        return PROJECT

    @property
    def execution_role_arn(self) -> str:
        """The role SageMaker's jobs and the pipeline itself run as."""
        return f"arn:aws:iam::{self.account}:role/{PROJECT}-sagemaker"

    @property
    def image(self) -> str:
        """One container for every step and for the endpoint, so library versions always match."""
        if self.region not in _SKLEARN_REGISTRY:
            raise ValueError(f"Add the scikit-learn registry account for {self.region} to pipeline/settings.py")
        return f"{_SKLEARN_REGISTRY[self.region]}.dkr.ecr.{self.region}.amazonaws.com/sagemaker-scikit-learn:{_SKLEARN_TAG}"

    def s3(self, *parts: str) -> str:
        return "/".join([f"s3://{self.bucket}", *parts])

    @classmethod
    def from_aws(cls, session) -> "Settings":
        account = session.client("sts").get_caller_identity()["Account"]
        return cls(account=account, region=session.region_name or os.environ.get("AWS_REGION", "us-west-2"))
