"""KFP component for MLflow Model Registry (self-contained, KFP standard)."""

from typing import NamedTuple

from kfp import dsl


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def register_model(
    onnx_model: dsl.Input[dsl.Model],
    evaluation_report: dsl.Input[dsl.Artifact],
    openvino_validation_report: dsl.Input[dsl.Artifact],
    training_metadata: dsl.Input[dsl.Artifact],
    mlflow_run_id: str,
    mlflow_experiment_id: str,
    mlflow_evaluation_run_id: str = "",
    min_accuracy: float = 0.85,
    registered_model_name: str = "iris-randomforest",
    model_description: str = "Iris RandomForest (scikit-learn) with ONNX + OpenVINO validation",
) -> NamedTuple("Outputs", [("registered_model_name", str), ("registered_model_version", str)]):
    """Register the sklearn model version; attach ONNX artifacts; refuse unless
    evaluation PASSED at the configured accuracy and OpenVINO validation PASSED."""
    import json
    import os
    import time

    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    from mlflow.tracking import MlflowClient
    from mlflow.exceptions import MlflowException

    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not uri or uri.startswith(("sqlite", "file")):
        uri = "https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow"
        os.environ["MLFLOW_TRACKING_URI"] = uri
    if not os.environ.get("MLFLOW_TRACKING_AUTH"):
        os.environ["MLFLOW_TRACKING_AUTH"] = "kubernetes-namespaced"
    client = MlflowClient()

    with open(evaluation_report.path, encoding="utf-8") as h:
        evaluation = json.load(h)
    with open(openvino_validation_report.path, encoding="utf-8") as h:
        ov_report = json.load(h)
    with open(training_metadata.path, encoding="utf-8") as h:
        metadata = json.load(h)

    # ---- hard gates ---------------------------------------------------------
    if evaluation.get("status") != "PASSED":
        raise RuntimeError(
            f"refusing to register: evaluation status {evaluation.get('status')!r}.")
    if float(evaluation.get("accuracy", 0.0)) < float(min_accuracy):
        raise RuntimeError(
            f"refusing to register: accuracy {evaluation.get('accuracy')} < "
            f"required {min_accuracy}.")
    if not ov_report.get("passed"):
        raise RuntimeError(
            f"refusing to register: OpenVINO agreement "
            f"{ov_report.get('agreement_pct')}% below threshold.")
    if not mlflow_run_id:
        raise RuntimeError("refusing to register: no MLflow run id.")

    run = client.get_run(mlflow_run_id)
    source_uri = f"{run.info.artifact_uri}/model"

    try:
        client.create_registered_model(registered_model_name)
        print("created registered model", registered_model_name)
    except MlflowException:
        print("registered model already exists:", registered_model_name)

    tags = {
        "model_type": metadata.get("algorithm", "RandomForestClassifier"),
        "dataset": "Iris",
        "framework": "scikit-learn",
        "conversion_format": "ONNX",
        "runtime_validation": "OpenVINO",
        "evaluation_status": "PASSED",
        "openvino_agreement_pct": str(ov_report.get("agreement_pct")),
        "min_accuracy": str(min_accuracy),
        "source_pipeline": "iris-kfp-mlflow",
        "evaluation_run_id": mlflow_evaluation_run_id or "",
    }
    mv = client.create_model_version(
        name=registered_model_name, source=source_uri, run_id=mlflow_run_id,
        tags=tags, description=model_description)
    version = str(mv.version)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        mv = client.get_model_version(registered_model_name, version)
        if mv.status == "READY":
            break
        if mv.status == "FAILED_REGISTRATION":
            raise RuntimeError(
                f"registration FAILED for {registered_model_name} v{version}.")
        time.sleep(2)
    else:
        raise RuntimeError(f"registration timed out for {registered_model_name} v{version}.")

    for artifact in ("model.onnx", "model-ov.onnx"):
        local = os.path.join(onnx_model.path, artifact)
        if os.path.exists(local):
            client.log_artifact(mlflow_run_id, local, artifact_path="onnx")
    client.set_model_version_tag(registered_model_name, version, "onnx_artifact", "onnx/model.onnx")
    if os.path.exists(os.path.join(onnx_model.path, "model-ov.onnx")):
        client.set_model_version_tag(registered_model_name, version,
                                     "onnx_openvino_compatible", "onnx/model-ov.onnx")

    print("registered", registered_model_name, "version", version, "(run", mlflow_run_id + ")")
    outputs = NamedTuple("Outputs", [("registered_model_name", str), ("registered_model_version", str)])
    return outputs(registered_model_name, version)
