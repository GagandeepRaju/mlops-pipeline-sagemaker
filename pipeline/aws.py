"""Small helpers shared by the scripts that talk to AWS."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from .settings import Settings

STEPS_DIR = Path(__file__).resolve().parents[1] / "steps"


def connect():
    session = boto3.session.Session(region_name=os.environ.get("AWS_REGION", "us-west-2"))
    return session, Settings.from_aws(session)


def exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as error:
        if error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise


def code_version(folder: Path = STEPS_DIR) -> str:
    """A short fingerprint of the step code. The same code always gets the same one."""
    digest = hashlib.sha256()
    for file in sorted(folder.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()[:16]


def serving_archive(folder: Path = STEPS_DIR) -> bytes:
    """The archive the endpoint's container downloads to get its serving code."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(folder / "inference.py", arcname="inference.py")
    return buffer.getvalue()


def upload_code(s3, settings: Settings) -> str:
    """Puts the step code in S3 under its fingerprint and returns that folder's URL."""
    version = code_version()
    prefix = f"code/{version}"
    if not exists(s3, settings.bucket, f"{prefix}/sourcedir.tar.gz"):
        for file in sorted(STEPS_DIR.glob("*.py")):
            s3.upload_file(str(file), settings.bucket, f"{prefix}/{file.name}")
        # Uploaded last: its presence marks the folder as complete.
        s3.put_object(Bucket=settings.bucket, Key=f"{prefix}/sourcedir.tar.gz", Body=serving_archive())
    return settings.s3(prefix)


def read_json(s3, url: str) -> dict:
    bucket, _, key = url.removeprefix("s3://").partition("/")
    return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())


def summary(text: str) -> None:
    """Prints, and also adds to the run's summary page when running in GitHub Actions."""
    print(text)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a") as file:
            file.write(text + "\n")
