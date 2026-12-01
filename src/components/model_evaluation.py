"""KFP component for model evaluation (self-contained, KFP standard)."""

from typing import NamedTuple

from kfp import dsl


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def evaluate_model(
    model: dsl.Input[dsl.Model],
    test_dataset: dsl.Input[dsl.Dataset],
    evaluation_report: dsl.Output[dsl.Artifact],
    confusion_matrix_json: dsl.Output[dsl.Artifact],
    classification_report_json: dsl.Output[dsl.Artifact],
    mlflow_run_id: str = "",
    min_accuracy: float = 0.85,
    min_f1_macro: float = 0.85,
) -> NamedTuple("Outputs", [("evaluation_status", str), ("accuracy", float), ("f1_macro", float)]):
    """Score the test split, enforce thresholds, log to the shared MLflow run."""
    import json
    import os

    import joblib
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
        precision_recall_fscore_support,
    )

    def _mlflow_log():
        if not mlflow_run_id:
            return
        try:
            os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
            from mlflow.tracking import MlflowClient
            uri = os.environ.get("MLFLOW_TRACKING_URI", "")
            if not uri or uri.startswith(("sqlite", "file")):
                uri = "https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow"
                os.environ["MLFLOW_TRACKING_URI"] = uri
            if not os.environ.get("MLFLOW_TRACKING_AUTH"):
                os.environ["MLFLOW_TRACKING_AUTH"] = "kubernetes-namespaced"
            client = MlflowClient()
            client.log_metric(mlflow_run_id, "eval_accuracy", accuracy)
            client.log_metric(mlflow_run_id, "eval_f1_macro", float(f1_macro))
            client.set_tag(mlflow_run_id, "evaluation_status", report["status"])
            client.log_artifact(mlflow_run_id, evaluation_report.path, "evaluation")
            client.log_artifact(mlflow_run_id, confusion_matrix_json.path, "evaluation")
            client.log_artifact(mlflow_run_id, classification_report_json.path, "evaluation")
        except Exception as exc:
            print("WARNING: MLflow eval logging skipped:", exc)

    with open(model.path, "rb") as h:
        bundle = joblib.load(h)
    clf = bundle["model"]
    class_names = bundle.get("class_names") or ["setosa", "versicolor", "virginica"]
    feature_names = bundle.get("feature_names") or [
        "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]

    df = pd.read_csv(test_dataset.path)
    X, y_true = df[feature_names], df["target"].astype(int)
    y_pred = clf.predict(X)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report_text = classification_report(y_true, y_pred, target_names=class_names,
                                        zero_division=0)
    print("evaluation: accuracy=%.4f f1_macro=%.4f" % (accuracy, f1_macro))

    failed = accuracy < min_accuracy or float(f1_macro) < min_f1_macro
    status = "FAILED" if failed else "PASSED"
    if failed:
        print("ERROR: thresholds not met (min_accuracy", min_accuracy,
              "min_f1_macro", min_f1_macro, ")")

    report = {
        "accuracy": accuracy,
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_w),
        "recall_weighted": float(recall_w),
        "f1_weighted": float(f1_w),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "n_test_samples": int(X.shape[0]),
        "thresholds": {"min_accuracy": min_accuracy, "min_f1_macro": min_f1_macro},
        "status": status,
    }
    with open(evaluation_report.path, "w", encoding="utf-8") as h:
        json.dump(report, h, indent=2)
    with open(confusion_matrix_json.path, "w", encoding="utf-8") as h:
        json.dump({"class_names": class_names, "matrix": cm.tolist()}, h, indent=2)
    with open(classification_report_json.path, "w", encoding="utf-8") as h:
        json.dump({"report": report_text, "class_names": class_names}, h, indent=2)

    _mlflow_log()
    outputs = NamedTuple("Outputs", [("evaluation_status", str), ("accuracy", float), ("f1_macro", float)])
    return outputs(status, accuracy, float(f1_macro))
