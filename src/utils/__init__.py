"""Shared utilities for the Iris KFP pipeline (imported inside components and tests).

Each module in this package is dependency-light so it can be imported inside
KFP component functions as well as in unit tests:

- ``s3_utils``        - S3/MinIO object storage helpers (boto3)
- ``mlflow_utils``    - MLflow tracking/registry helpers (mlflow)
- ``validation_utils``- dataset schema validation helpers (pandas)
- ``onnx_ov_utils``   - ONNX graph rewriting + OpenVINO validation (onnx, openvino)

The package ships inside the single component container image; components add
the package root to ``sys.path`` before importing.
"""

__all__ = [
    "mlflow_utils",
    "onnx_ov_utils",
    "s3_utils",
    "validation_utils",
]
