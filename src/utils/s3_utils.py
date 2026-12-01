"""S3 object-storage helpers shared by data-preparation components.

All helpers take an explicit endpoint URL, region and bucket so no
infrastructure value is ever hardcoded. Credentials are never accepted as
function arguments: boto3 resolves them from the standard environment chain
(AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, optional AWS_SESSION_TOKEN, or the
pod's IRSA service account) after :func:`boto3.client` is constructed with
``aws_access_key_id=None, aws_secret_access_key=None``.

The component reads those variables from a Kubernetes Secret mounted by the
pipeline (see ``src/pipeline/iris_pipeline.py``), keeping them out of pipeline
parameters and logs.
"""

from __future__ import annotations

import os
from typing import Any, Optional



# Environment variables read at client-construction time (populated from a
# Kubernetes Secret by the pipeline; see iris_pipeline.py).
ENV_ENDPOINT = "ML_PIPELINE_S3_ENDPOINT"
ENV_REGION = "ML_PIPELINE_S3_REGION"
ENV_ACCESS_KEY = "AWS_ACCESS_KEY_ID"
ENV_SECRET_KEY = "AWS_SECRET_ACCESS_KEY"
ENV_SESSION_TOKEN = "AWS_SESSION_TOKEN"


class S3ClientError(RuntimeError):
    """Raised when the S3 client cannot be constructed or reached."""


def build_s3_client(
    endpoint_url_env: str = ENV_ENDPOINT,
    region_env: str = ENV_REGION,
) -> Any:
    """Create a boto3 client from environment-provided configuration.

    Credentials are intentionally NOT parameters of this function: boto3's
    default credential chain picks them up from ``AWS_ACCESS_KEY_ID`` /
    ``AWS_SECRET_ACCESS_KEY`` (mounted from a Kubernetes Secret) or from the
    pod's workload identity when key-based credentials are absent.
    """
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:  # pragma: no cover - guarded by image contents
        raise S3ClientError(
            "boto3 is not installed in this environment. Add it to the "
            "component image or set env_vars on the KFP task in development."
        ) from exc

    endpoint_url = os.environ.get(endpoint_url_env) or None
    region = os.environ.get(region_env) or None
    kwargs: dict[str, Any] = {
        "aws_access_key_id": os.environ.get(ENV_ACCESS_KEY) or None,
        "aws_secret_access_key": os.environ.get(ENV_SECRET_KEY) or None,
        "aws_session_token": os.environ.get(ENV_SESSION_TOKEN) or None,
        "config": Config(
            retries={"max_attempts": 5, "mode": "adaptive"},
            connect_timeout=10,
            read_timeout=60,
            s3={"addressing_style": "path"},
        ),
    }
    if endpoint_url:
        kwargs["endpoint_url"] = endpoint_url
    if region:
        kwargs["region_name"] = region
    try:
        client = boto3.client("s3", **kwargs)
    except Exception as exc:  # botocore exception types vary across versions
        raise S3ClientError(f"failed to construct S3 client: {exc}") from exc
    return client


def object_exists(client: Any, bucket: str, key: str) -> bool:
    """Return True when the object exists and is readable."""
    try:
        client.head_object(Bucket=bucket, Key=key)
        return True
    except Exception:
        return False


def list_candidate_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    """List object keys under *prefix* (raw prefix, no mutation)."""
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


def resolve_dataset_key(client: Any, bucket: str, prefix: str) -> str:
    """Resolve the dataset object key from a bucket and raw prefix.

    Supports the four required scenarios without rewriting the user's input:

    1. prefix is the exact object key (bucket root or any depth)
    2. prefix is the object key without the ``.csv`` extension
    3. prefix is a folder (trailing or missing slash) holding exactly one CSV
    4. prefix is an object prefix holding several CSVs -> the
       lexicographically greatest key wins (latest-upload convention used by
       ``scripts/generate_iris_dataset.py``)

    Raises ``DatasetValidationError`` with an actionable message when nothing
    usable is found.
    """
    from utils.validation_utils import DatasetValidationError

    prefix = (prefix or "").strip()
    if not prefix:
        raise DatasetValidationError(
            "s3_prefix is empty. Provide the dataset object key, or the "
            "folder/prefix that contains exactly one CSV dataset."
        )

    # Scenarios 1-2: the prefix IS the object key.
    if object_exists(client, bucket, prefix):
        return prefix
    if not prefix.endswith("/") and object_exists(client, bucket, f"{prefix}.csv"):
        return f"{prefix}.csv"

    # Scenarios 3-4: prefix is a folder or object prefix; search below it.
    search_prefix = prefix if prefix.endswith("/") else f"{prefix}/"
    keys = list_candidate_keys(client, bucket, search_prefix)
    csv_keys = [
        k for k in keys
        if k.lower().endswith(".csv")
        and not k.split("/")[-1].startswith("._")
    ]
    if not csv_keys:
        if keys:
            sample = keys[:5]
            raise DatasetValidationError(
                f"objects exist under s3://{bucket}/{search_prefix} but none is "
                f"a CSV: {sample}{'...' if len(keys) > 5 else ''}. Upload the "
                "dataset as a .csv file or set s3_prefix to the exact object key."
            )
        raise DatasetValidationError(
            f"no objects found under s3://{bucket}/{search_prefix}. Verify the "
            "bucket and prefix, and that the S3 credentials allow listing."
        )
    if len(csv_keys) == 1:
        return csv_keys[0]
    chosen = max(csv_keys)
    print(
        "multiple CSVs under s3://%s/%s; selecting latest: %s",
        bucket, search_prefix, chosen,
    )
    return chosen


def download_to_file(client: Any, bucket: str, key: str, local_path: str) -> str:
    """Download an S3 object to a local file and return the local path."""
    client.download_file(bucket, key, local_path)
    return local_path
