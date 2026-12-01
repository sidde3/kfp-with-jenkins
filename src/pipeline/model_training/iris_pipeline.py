"""The Iris KFP v2 pipeline - six DAG stages, all components self-contained.

DAG:

    1 download_from_s3 (emits dataset_csv + dataset_source)
        -> 2 inspect_and_validate_dataset
        -> 3 split_dataset (train 70 / validation 15 / test 15)
              -> 4 train_model
                    -> 5 log_training_to_mlflow (run_id, experiment_id)
                    -> 6 evaluate_model (on test split)
                          -> 6b log_evaluation_to_mlflow (separate experiment;
                              acceptance gate at min_accuracy)
                    -> 7 convert_and_validate_onnx (OpenVINO validation)
                          -> 8 register_model (gated on eval + acceptance + OV)

All components are fully self-contained (KFP lightweight-component standard):
each carries its complete code inside its function body - no local helper
imports, no ConfigMap dependencies. Base image: the RHOAI DS runtime.
"""

import os
import sys

from kfp import compiler, dsl
from kfp import kubernetes

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.environ.get("IRIS_SRC") or os.path.dirname(os.path.dirname(_HERE))
for _p in (_SRC, _HERE):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

from components.data_preparation import (  # noqa: E402
    download_from_s3,
    inspect_and_validate_dataset,
    split_dataset,
)
from components.mlflow_evaluation import log_evaluation_to_mlflow  # noqa: E402
from components.mlflow_tracking import log_training_to_mlflow  # noqa: E402
from components.model_evaluation import evaluate_model  # noqa: E402
from components.model_registration import register_model  # noqa: E402
from components.model_training import train_model  # noqa: E402
from components.onnx_conversion import convert_and_validate_onnx  # noqa: E402

PIPELINE_NAME = "iris-kfp-mlflow"


@dsl.pipeline(
    name=PIPELINE_NAME,
    description="Iris RandomForest: S3 data -> training -> MLflow tracking -> "
                "evaluation -> ONNX + OpenVINO validation -> MLflow registry",
)
def iris_pipeline(
    # S3 configuration (non-secret)
    s3_bucket: str = "ml-datasets",
    s3_prefix: str = "iris/dataset/",
    # Hyperparameters
    n_estimators: int = 100,
    max_depth: int = 0,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    random_state: int = 42,
    # Data preparation (three-way stratified split)
    train_share: float = 0.70,
    validation_share: float = 0.15,
    random_seed: int = 42,
    # MLflow
    mlflow_experiment_name: str = "iris-kfp-training",
    mlflow_evaluation_experiment_name: str = "iris-kfp-evaluation",
    registered_model_name: str = "iris-randomforest",
    # Quality gates
    min_accuracy: float = 0.85,
    min_f1_macro: float = 0.85,
    agreement_threshold: float = 0.95,
    # Optional: explicit pip index for in-task package installs
    pip_index_url: str = "",
    pip_trusted_host: str = "",
):
    """Six-stage Iris training pipeline (see module docstring for the DAG)."""
    # ---- DAG 1: data preparation -------------------------------------------
    download_task = (
        download_from_s3(
            s3_bucket=s3_bucket,
            s3_prefix=s3_prefix,
        )
        .set_display_name("1. Download Dataset (S3)")
        .set_retry(num_retries=3, backoff_duration="5s", backoff_factor=2.0)
        .set_caching_options(enable_caching=False)
        .set_memory_limit("512Mi")
        .set_memory_request("256Mi")
        .set_cpu_limit("500m")
        .set_cpu_request("250m")
    )

    inspect_task = (
        inspect_and_validate_dataset(dataset_csv=download_task.outputs["dataset_csv"])
        .set_display_name("2. Inspect + Validate Dataset")
        .set_caching_options(enable_caching=False)
        .set_memory_limit("512Mi")
        .set_memory_request("256Mi")
        .set_cpu_limit("500m")
        .set_cpu_request("250m")
    )

    split_task = (
        split_dataset(
            dataset_csv=download_task.outputs["dataset_csv"],
            train_share=train_share,
            validation_share=validation_share,
            random_seed=random_seed,
        )
        .set_display_name("3. Stratified Split (70/15/15)")
        .set_caching_options(enable_caching=False)
        .set_memory_limit("512Mi")
        .set_memory_request("256Mi")
        .set_cpu_limit("500m")
        .set_cpu_request("250m")
    )

    # ---- DAG 2: training ----------------------------------------------------
    train_task = (
        train_model(
            train_dataset=split_task.outputs["train_dataset"],
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        .set_display_name("4. Train RandomForest")
        .set_caching_options(enable_caching=False)
        .set_memory_limit("1Gi")
        .set_memory_request("512Mi")
        .set_cpu_limit("1")
        .set_cpu_request("500m")
    )

    # ---- DAG 3: MLflow training tracking ------------------------------------
    mlflow_task = (
        log_training_to_mlflow(
            model=train_task.outputs["model"],
            training_metadata=train_task.outputs["training_metadata"],
            dataset_source=download_task.outputs["dataset_source"],
            mlflow_experiment_name=mlflow_experiment_name,
        )
        .set_display_name("5. Log Training to MLflow")
        .set_caching_options(enable_caching=False)
        .set_retry(num_retries=2, backoff_duration="10s")
        .set_memory_limit("1Gi")
        .set_memory_request("512Mi")
        .set_cpu_limit("1")
        .set_cpu_request("500m")
    )

    # ---- DAG 4: evaluation (test split + shared MLflow run) -----------------
    eval_task = (
        evaluate_model(
            model=train_task.outputs["model"],
            test_dataset=split_task.outputs["test_dataset"],
            mlflow_run_id=mlflow_task.outputs["mlflow_run_id"],
            min_accuracy=min_accuracy,
            min_f1_macro=min_f1_macro,
        )
        .set_display_name("6. Evaluate Model (thresholds)")
        .set_caching_options(enable_caching=False)
        .set_memory_limit("1Gi")
        .set_memory_request("512Mi")
        .set_cpu_limit("1")
        .set_cpu_request("500m")
    )

    # ---- DAG 6b: evaluation tracking under a SEPARATE experiment ------------
    mlflow_eval_task = (
        log_evaluation_to_mlflow(
            evaluation_report=eval_task.outputs["evaluation_report"],
            confusion_matrix_json=eval_task.outputs["confusion_matrix_json"],
            classification_report_json=eval_task.outputs["classification_report_json"],
            mlflow_run_id=mlflow_task.outputs["mlflow_run_id"],
            mlflow_evaluation_experiment_name=mlflow_evaluation_experiment_name,
            min_accuracy=min_accuracy,
        )
        .set_display_name("6b. Log Evaluation to MLflow (separate experiment)")
        .set_caching_options(enable_caching=False)
        .set_retry(num_retries=2, backoff_duration="10s")
        .set_memory_limit("1Gi")
        .set_memory_request("512Mi")
        .set_cpu_limit("1")
        .set_cpu_request("500m")
    )

    # ---- DAG 5: ONNX + OpenVINO validation ----------------------------------
    onnx_task = (
        convert_and_validate_onnx(
            model=train_task.outputs["model"],
            test_dataset=split_task.outputs["test_dataset"],
            mlflow_run_id=mlflow_task.outputs["mlflow_run_id"],
            agreement_threshold=agreement_threshold,
            pip_index_url=pip_index_url,
            pip_trusted_host=pip_trusted_host,
        )
        .set_display_name("7. ONNX + OpenVINO Validation")
        .set_caching_options(enable_caching=False)
        .set_memory_limit("4Gi")
        .set_memory_request("2Gi")
        .set_cpu_limit("2")
        .set_cpu_request("1")
    )

    # ---- DAG 6: registration (gated on eval + acceptance + OV validation) ---
    register_task = (
        register_model(
            onnx_model=onnx_task.outputs["onnx_model"],
            evaluation_report=eval_task.outputs["evaluation_report"],
            openvino_validation_report=onnx_task.outputs["openvino_validation_report"],
            training_metadata=train_task.outputs["training_metadata"],
            mlflow_run_id=mlflow_task.outputs["mlflow_run_id"],
            mlflow_experiment_id=mlflow_task.outputs["mlflow_experiment_id"],
            mlflow_evaluation_run_id=mlflow_eval_task.outputs["mlflow_run_id"],
            min_accuracy=min_accuracy,
            registered_model_name=registered_model_name,
        )
        .set_display_name("8. Register Model in MLflow Registry")
        .set_caching_options(enable_caching=False)
        .set_retry(num_retries=1, backoff_duration="15s")
        .set_memory_limit("512Mi")
        .set_memory_request("256Mi")
        .set_cpu_limit("500m")
        .set_cpu_request("250m")
    )
