"""Shared constants for component packaging (imported by the pipeline, not
inside component bodies).

``utils`` ships to task pods via the ``iris-pipeline-utils`` ConfigMap mounted
at ``/utils``. The MLflow tasks additionally need the ``[kubernetes]`` extra
(auth plugin for RHOAI managed MLflow) plus the ML stack used to log models;
DAG 3 needs scikit-learn to ``mlflow.sklearn.log_model``.
"""

MLFLOW_VERSION = "3.14.0"
MLFLOW_EXTRA = f"mlflow[kubernetes]=={MLFLOW_VERSION}"

# DAG 3: loads the joblib bundle and calls mlflow.sklearn.log_model.
MLFLOW_PACKAGES = [
    MLFLOW_EXTRA,
    "scikit-learn==1.8.0",
    "joblib==1.5.3",
    "numpy==2.3.5",
    "pandas==2.2.3",
]

# DAG 6: talks to the Model Registry through MlflowClient only.
REGISTER_PACKAGES = [
    MLFLOW_EXTRA,
    "pandas==2.2.3",
    "numpy==2.3.5",
]

EVAL_PACKAGES = [
    "pandas==2.2.3",
    "numpy==2.3.5",
    "scikit-learn==1.8.0",
    "joblib==1.5.3",
]

ONNX_PACKAGES = [
    "pandas==2.2.3",
    "numpy==2.3.5",
    "scikit-learn==1.8.0",
    "joblib==1.5.3",
    "skl2onnx==1.20.0",
    "onnx==1.22.0",
    "onnxruntime==1.30.0",
    "openvino==2026.5.0",
]

