"""Download the validated ONNX model from the model-training pipeline's S3
output and stage the OVMS repository on a PVC. Corrected for:

1. RHOAI 3.5 managed-MLflow authentication from inside a task
   (MLFLOW_TRACKING_AUTH=kubernetes-namespaced via mlflow[kubernetes]>=3.11
   - the pod's service-account token + X-MLFLOW-WORKSPACE header). Plain
   `mlflow` without the [kubernetes] extra fails with UNAUTHENTICATED.
2. The OVMS model repository layout required by the kserve-ovms
   ServingRuntime (--model_path=/mnt/models, --model_name={{.Name}},
   single-model mode): /mnt/models/<model-name>/<version>/model.onnx.
   The MLflow download preserves the original artifact tree under
   <mount_path>/_mlflow_artifacts/ for traceability.
3. ReadWriteOnce PVCs (e.g. gp3-csi): model staging and predictor serving
   must not run concurrently on different nodes - run the pipeline while
   the InferenceService is scaled down, or accept same-node scheduling.

Compile:  python download_model_to_pvc_pipeline.py
Submit:   use scripts/02-submit-pipeline.sh (POC path) or your own client
          with parameters tracking_uri / model_uri / pvc_name.
"""

from kfp import compiler, dsl, kubernetes


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def download_model_to_pvc_component(
    tracking_uri: str,
    registered_model_name: str,
    model_version: str,
    onnx_artifact_subpath: str,
    model_name: str = "my-onnx-model",   # must equal the ISVC name (OVMS --model_name={{.Name}})
    version_dir: str = "1",              # OVMS versioned subdirectory (positive int)
    mount_path: str = "/mnt/models",
):
    """Download the ONNX model from the MLflow Model Registry and stage the
    OVMS repository layout on the PVC.

    Source resolution: the registered model version (registered_model_name +
    model_version) is looked up in the registry; its originating run is
    fetched and the single ONNX file at ``onnx_artifact_subpath`` (relative to
    the run's artifact root - e.g. ``onnx/model-ov.onnx``) is downloaded with
    a single-file artifact call (directory downloads through the managed
    MLflow artifact proxy fail with 500). The OpenVINO-compatible rewrite
    (``model-ov.onnx``) is preferred; it was parity-verified against
    scikit-learn by the training pipeline and is the file OVMS can serve.

    Auth: RHOAI 3.5 managed MLflow requires MLFLOW_TRACKING_AUTH=
    kubernetes-namespaced via mlflow[kubernetes] - set before the first call.
    """
    import json
    import os
    import pathlib
    import sys

    # RHOAI managed-MLflow auth: SA token + workspace header; must be set
    # BEFORE the first MLflow client/REST call.
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    os.environ["MLFLOW_TRACKING_AUTH"] = "kubernetes-namespaced"

    import mlflow
    import onnx
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    mv = client.get_model_version(registered_model_name, model_version)
    run_id = mv.run_id
    print(f"registry: {registered_model_name} v{mv.version} (run {run_id}, status {mv.status})")

    # 1. Download the single ONNX file from the run's artifact tree.
    os.makedirs(pathlib.Path(mount_path) / "_mlflow_artifacts", exist_ok=True)
    local_file = pathlib.Path(
        client.download_artifacts(run_id, onnx_artifact_subpath,
                                  str(pathlib.Path(mount_path) / "_mlflow_artifacts"))
    )
    print(f"downloaded: {local_file} ({local_file.stat().st_size} bytes)")

    # 2. Validate before staging - fail the task on a broken model.
    model = onnx.load(str(local_file))
    onnx.checker.check_model(model, full_check=True)
    io_summary = ", ".join(
        f"{v.name}{[d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]}"
        for v in model.graph.input
    )
    print(f"ONNX validation passed: {local_file.name} "
          f"({local_file.stat().st_size} bytes, inputs: {io_summary})")

    # 3. Stage the OVMS repository layout: <mount>/<model_name>/<version>/model.onnx
    if not (version_dir.isdigit() and int(version_dir) > 0):
        raise ValueError(f"version_dir must be a positive integer, got {version_dir!r}")
    target_dir = pathlib.Path(mount_path) / model_name / version_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "model.onnx"
    # Weights may live in a sidecar "<uuid>.data" file (ONNX external data) that
    # a plain copy would drop - re-save inline to make the staged file self-contained.
    onnx.save_model(model, str(target), save_as_external_data=False)
    onnx.checker.check_model(str(target), full_check=True)

    # 4. Validation report next to the model directory - deployment gate.
    import datetime

    def dims(v):
        return [d.dim_value if d.HasField("dim_value") else d.dim_param
                for d in v.type.tensor_type.shape.dim]

    report = {
        "model_file": str(target),
        "registry_model": registered_model_name,
        "registry_version": model_version,
        "source_run_id": run_id,
        "source_artifact": onnx_artifact_subpath,
        "checks": [
            {"check": "onnx-load", "passed": True, "detail": "protobuf parsed"},
            {"check": "onnx-checker", "passed": True,
             "detail": "onnx.checker.check_model passed (full check)"},
            {"check": "ovms-layout",
             "passed": True,
             "detail": f"{target_dir} contains version directory '{version_dir}'"},
        ],
        "inputs": [{"name": v.name,
                    "dtype": onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type),
                    "shape": dims(v)} for v in model.graph.input],
        "outputs": [{"name": v.name,
                     "dtype": onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type),
                     "shape": dims(v)} for v in model.graph.output],
        "result": "PASS",
        "validated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    report_path = pathlib.Path(mount_path) / model_name / "validation-report.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("Staged OVMS model repository:")
    print(f"  {target}  ({target.stat().st_size} bytes)")
    print(f"  validation report: {report_path}")
    print(f"  (downloaded original kept under {mount_path}/_mlflow_artifacts)")


@dsl.pipeline(
    name="mlflow-to-pvc-downloader",
    description="Pull a registered ONNX model from the MLflow Model Registry, "
                "validate it, and stage the OVMS model repository on a PVC.",
)
def mlflow_to_pvc_pipeline(
    tracking_uri: str = "https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow",
    registered_model_name: str = "iris-randomforest",
    model_version: str = "3",
    onnx_artifact_subpath: str = "onnx/model-ov.onnx",
    model_name: str = "my-onnx-model",
    version_dir: str = "1",
    pvc_name: str = "onnx-model-storage",  # RWO gp3-csi PVC (pvc-onnx-model.yaml)
):
    download_task = download_model_to_pvc_component(
        tracking_uri=tracking_uri,
        registered_model_name=registered_model_name,
        model_version=model_version,
        onnx_artifact_subpath=onnx_artifact_subpath,
        model_name=model_name,
        version_dir=version_dir,
        mount_path="/mnt/models",
    )

    download_task.set_memory_limit("2Gi").set_memory_request("1Gi")

    kubernetes.mount_pvc(
        task=download_task,
        pvc_name=pvc_name,
        mount_path="/mnt/models",
    )




if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=mlflow_to_pvc_pipeline,
        package_path="download_model_to_pvc_pipeline.yaml",
    )
    print("Pipeline compiled successfully to 'download_model_to_pvc_pipeline.yaml'")
