"""KFP component for MLflow training tracking (self-contained, KFP standard)."""

from typing import NamedTuple

from kfp import dsl


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def log_training_to_mlflow(
    model: dsl.Input[dsl.Model],
    training_metadata: dsl.Input[dsl.Artifact],
    dataset_source: dsl.Input[dsl.Artifact],
    mlflow_experiment_name: str = "iris-kfp-training",
) -> NamedTuple("Outputs", [("mlflow_run_id", str), ("mlflow_experiment_id", str)]):
    """Create/reuse the MLflow run; log training params, data source, model.

    Reuses the platform-injected run when present; otherwise creates the run
    that the rest of the DAG logs into (single source of run identity).
    """
    import json
    import os
    import tempfile

    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

    import joblib
    import mlflow
    from mlflow.tracking import MlflowClient

    def _resolve_uri():
        # Prefer an injected HTTP(S) URI; fall back to the managed MLflow
        # endpoint (a workbench-injected sqlite/file URI cannot work in a pod).
        injected = os.environ.get("MLFLOW_TRACKING_URI", "")
        if injected and not injected.startswith(("sqlite", "file")):
            return injected
        return MANAGED_MLFLOW_URI

    MANAGED_MLFLOW_URI = "https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow"
    uri = _resolve_uri()
    os.environ["MLFLOW_TRACKING_URI"] = uri
    if not os.environ.get("MLFLOW_TRACKING_AUTH"):
        os.environ["MLFLOW_TRACKING_AUTH"] = "kubernetes-namespaced"
    print("MLflow version:", mlflow.__version__)
    print("Tracking URI:", uri)

    client = MlflowClient()
    exp = client.get_experiment_by_name(mlflow_experiment_name)
    if exp is None:
        try:
            experiment_id = client.create_experiment(mlflow_experiment_name)
        except Exception:
            exp = client.get_experiment_by_name(mlflow_experiment_name)
            if exp is None:
                raise
            experiment_id = exp.experiment_id
    elif exp.lifecycle_stage == "deleted":
        client.restore_experiment(exp.experiment_id)
        experiment_id = exp.experiment_id
    else:
        experiment_id = exp.experiment_id

    run_name = f"iris-training-{os.environ.get('KFP_RUN_ID', 'local')}"
    injected_run = os.environ.get("MLFLOW_RUN_ID")
    if injected_run:
        try:
            client.get_run(injected_run)
            run_id, reused = injected_run, True
        except Exception:
            run_id, reused = None, False
    else:
        run_id, reused = None, False
    if not run_id:
        run_id = client.create_run(experiment_id, run_name=run_name).info.run_id
    print("MLflow run", run_id, "(reused=%s)" % reused, "in experiment", experiment_id)

    with open(training_metadata.path, encoding="utf-8") as h:
        metadata = json.load(h)
    with open(dataset_source.path, encoding="utf-8") as h:
        source = json.load(h)

    hyper = metadata.get("hyperparameters", {})
    params = {
        "algorithm": metadata.get("algorithm", "RandomForestClassifier"),
        "n_estimators": hyper.get("n_estimators"),
        "max_depth": hyper.get("max_depth"),
        "min_samples_split": hyper.get("min_samples_split"),
        "min_samples_leaf": hyper.get("min_samples_leaf"),
        "random_state": hyper.get("random_state"),
        "training_dataset_size": metadata.get("training_dataset_size"),
        "n_features": metadata.get("n_features"),
        "n_classes": metadata.get("n_classes"),
        # data provenance
        "data_source_type": source.get("source_type", "s3"),
        "data_source_uri": source.get("s3_uri", ""),
        "data_source_bucket": source.get("s3_bucket", ""),
        "data_source_prefix": source.get("s3_prefix", ""),
        "data_source_key": source.get("s3_key", ""),
        "data_source_size_bytes": source.get("object_size_bytes", 0),
    }
    for k, v in params.items():
        if v is not None:
            try:
                client.log_param(run_id, k, v if isinstance(v, str) else str(v))
            except Exception as exc:
                print("WARNING: param", k, "not logged:", exc)

    for k, v in {"training_duration_seconds": metadata.get("training_duration_seconds", 0.0)}.items():
        try:
            client.log_metric(run_id, k, float(v))
        except Exception as exc:
            print("WARNING: metric", k, "not logged:", exc)

    tags = {
        "mlflow.runName": run_name,
        "pipeline_stage": "training",
        "algorithm": metadata.get("algorithm", "RandomForestClassifier"),
        "dataset": "Iris",
        "framework": "scikit-learn",
        "data_source_uri": source.get("s3_uri", ""),
    }
    for k, v in tags.items():
        try:
            client.set_tag(run_id, k, str(v))
        except Exception as exc:
            print("WARNING: tag", k, "not set:", exc)

    with open(model.path, "rb") as h:
        bundle = joblib.load(h)
    with mlflow.start_run(run_id=run_id):
        mlflow.sklearn.log_model(
            sk_model=bundle["model"],
            name="model",
            signature=None,
            input_example=None,
            # RandomForest internals are not in skops' default trusted list.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        joblib.dump(bundle, os.path.join(tmpdir, "bundle.joblib"))
        client.log_artifacts(run_id, tmpdir, artifact_path="trained_model")

    print("logged training to MLflow run", run_id)
    outputs = NamedTuple("Outputs", [("mlflow_run_id", str), ("mlflow_experiment_id", str)])
    return outputs(run_id, str(experiment_id))
