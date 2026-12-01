"""KFP component for MLflow evaluation tracking (self-contained, KFP standard)."""

from typing import NamedTuple

from kfp import dsl


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def log_evaluation_to_mlflow(
    evaluation_report: dsl.Input[dsl.Artifact],
    confusion_matrix_json: dsl.Input[dsl.Artifact],
    classification_report_json: dsl.Input[dsl.Artifact],
    mlflow_run_id: str,
    mlflow_evaluation_experiment_name: str = "iris-kfp-evaluation",
    min_accuracy: float = 0.90,
) -> NamedTuple("Outputs", [("mlflow_run_id", str), ("mlflow_experiment_id", str),
                            ("evaluation_status", str), ("accuracy", float)]):
    """Log evaluation artifacts under a SEPARATE MLflow experiment; enforce the
    configured minimum accuracy (acceptance gate for registration)."""
    import json
    import os

    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not uri or uri.startswith(("sqlite", "file")):
        uri = "https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow"
        os.environ["MLFLOW_TRACKING_URI"] = uri
    if not os.environ.get("MLFLOW_TRACKING_AUTH"):
        os.environ["MLFLOW_TRACKING_AUTH"] = "kubernetes-namespaced"
    print("Tracking URI:", uri)

    client = MlflowClient()
    exp = client.get_experiment_by_name(mlflow_evaluation_experiment_name)
    if exp is None:
        try:
            experiment_id = client.create_experiment(mlflow_evaluation_experiment_name)
        except Exception:
            exp = client.get_experiment_by_name(mlflow_evaluation_experiment_name)
            experiment_id = exp.experiment_id
    else:
        experiment_id = exp.experiment_id

    with open(evaluation_report.path, encoding="utf-8") as h:
        evaluation = json.load(h)
    accuracy = float(evaluation.get("accuracy", 0.0))

    run_name = f"iris-evaluation-{os.environ.get('KFP_RUN_ID', 'local')}"
    run_id = client.create_run(experiment_id, run_name=run_name).info.run_id
    print("MLflow evaluation run", run_id, "in experiment", experiment_id)

    for k, v in {
        "training_run_id": mlflow_run_id,
        "test_rows": evaluation.get("n_test_samples"),
        "thresholds": evaluation.get("thresholds"),
    }.items():
        if v is not None:
            try:
                client.log_param(run_id, k, v if isinstance(v, str) else str(v))
            except Exception as exc:
                print("WARNING: param", k, "not logged:", exc)
    for k, v in {
        "accuracy": accuracy,
        "precision_macro": evaluation.get("precision_macro", 0.0),
        "recall_macro": evaluation.get("recall_macro", 0.0),
        "f1_macro": evaluation.get("f1_macro", 0.0),
        "precision_weighted": evaluation.get("precision_weighted", 0.0),
        "recall_weighted": evaluation.get("recall_weighted", 0.0),
        "f1_weighted": evaluation.get("f1_weighted", 0.0),
    }.items():
        try:
            client.log_metric(run_id, k, float(v))
        except Exception as exc:
            print("WARNING: metric", k, "not logged:", exc)
    for k, v in {"mlflow.runName": run_name, "pipeline_stage": "evaluation",
                 "evaluation_status": evaluation.get("status")}.items():
        try:
            client.set_tag(run_id, k, str(v))
        except Exception as exc:
            print("WARNING: tag", k, "not set:", exc)
    for artifact in (evaluation_report, confusion_matrix_json, classification_report_json):
        try:
            client.log_artifact(run_id, artifact.path, "evaluation")
        except Exception as exc:
            print("WARNING: artifact not logged:", exc)

    status = "FAILED" if accuracy < float(min_accuracy) else "PASSED"
    try:
        client.set_tag(run_id, "acceptance", status)
    except Exception:
        pass
    print("evaluation status:", status, "(accuracy", str(accuracy) + ")")

    outputs = NamedTuple("Outputs", [("mlflow_run_id", str), ("mlflow_experiment_id", str),
                                     ("evaluation_status", str), ("accuracy", float)])
    return outputs(run_id, str(experiment_id), status, accuracy)
