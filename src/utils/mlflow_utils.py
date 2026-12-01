"""MLflow tracking/registry helpers shared by the tracking components.

Design decisions (why this looks the way it does):

- ``mlflow[kubernetes]>=3.11`` is required on RHOAI 3.5 managed MLflow: the
  ``[kubernetes]`` extra ships the auth plugin used by
  ``MLFLOW_TRACKING_AUTH=kubernetes-namespaced``. Without it MLflow calls fail
  with ``UNAUTHENTICATED`` even when the cluster RBAC is correct.
- The cluster side needs a RoleBinding of the task's service account to the
  ClusterRole ``mlflow-operator-mlflow-integration``; without it calls fail
  with ``PERMISSION_DENIED``. See README section I for the exact command.
- Pipeline-level (platform) tracking and component-level tracking are related
  but independent: RHOAI can attach an automatic pipeline-associated MLflow run
  to the pipeline execution. This project keeps ONE component-created run per
  pipeline execution and threads its IDs through the DAG, so every component
  logs to the same run. When the platform injects ``MLFLOW_RUN_ID`` (managed
  mode), the first component reuses that run instead of creating a new one.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional



# RHOAI managed-MLflow env injection points. All are optional; every helper
# falls back to explicit parameters when they are absent.
ENV_TRACKING_URI = "MLFLOW_TRACKING_URI"
ENV_RUN_ID = "MLFLOW_RUN_ID"
ENV_EXPERIMENT_ID = "MLFLOW_EXPERIMENT_ID"
ENV_TRACKING_AUTH = "MLFLOW_TRACKING_AUTH"

DEFAULT_AUTH_MODE = "kubernetes-namespaced"

# Endpoint of the RHOAI managed MLflow instance (published on the MLflow CR:
# `oc get mlflow <name> -o jsonpath="{.status.url}"`). Used only when the
# injected MLFLOW_TRACKING_URI is not a real server URI: with
# injectUserEnvVars=true the platform copies the WORKBENCH env into task
# pods, and notebooks default to a local sqlite store
# (MLFLOW_TRACKING_URI=sqlite:////mlflow.db) which cannot work in a task pod.
MANAGED_MLFLOW_URI = "https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow"


class MLflowConfigError(RuntimeError):
    """Raised when MLflow connectivity is misconfigured."""


def resolve_tracking_uri() -> str:
    """Return a usable MLflow tracking URI for this task.

    Prefers a platform-injected HTTP(S) URI; falls back to the managed MLflow
    endpoint when the injection carried a local store URI (sqlite/file) that
    cannot work inside a task pod.
    """
    injected = os.environ.get(ENV_TRACKING_URI, "")
    if injected and not injected.startswith(("sqlite", "file")):
        return injected
    return MANAGED_MLFLOW_URI


def configure_mlflow_environment(auth_mode: Optional[str] = None) -> dict:
    """Set the env vars RHOAI managed MLflow requires BEFORE the first client call.

    Exports the resolved tracking URI into MLFLOW_TRACKING_URI (overriding a
    bogus injected local-store value). Returns the effective configuration.
    Idempotent.
    """
    if auth_mode:
        os.environ[ENV_TRACKING_AUTH] = auth_mode
    elif DEFAULT_AUTH_MODE and not os.environ.get(ENV_TRACKING_AUTH):
        os.environ[ENV_TRACKING_AUTH] = DEFAULT_AUTH_MODE
    os.environ[ENV_TRACKING_URI] = resolve_tracking_uri()
    return {
        "tracking_uri": os.environ.get(ENV_TRACKING_URI, "(unset)"),
        "run_id": os.environ.get(ENV_RUN_ID, "(unset)"),
        "experiment_id": os.environ.get(ENV_EXPERIMENT_ID, "(unset)"),
        "tracking_auth": os.environ.get(ENV_TRACKING_AUTH, "(unset)"),
    }


def get_client(tracking_uri: Optional[str] = None) -> Any:
    """Create an authenticated ``MlflowClient`` for the resolved tracking URI."""
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = tracking_uri or resolve_tracking_uri()
    try:
        return MlflowClient(tracking_uri=uri)
    except Exception as exc:
        raise MLflowConfigError(
            f"failed to create MLflow client for tracking URI {uri!r}: {exc}"
        ) from exc


def ensure_experiment(
    client: Any,
    experiment_name: str,
) -> str:
    """Return the experiment ID for *experiment_name*, creating it if needed.

    Also restores a soft-deleted experiment when one exists under the same
    name (MLflow keeps the name reserved otherwise).
    """
    from mlflow.exceptions import MlflowException

    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        try:
            exp_id = client.create_experiment(experiment_name)
            print("created MLflow experiment", experiment_name, "(id %s)" % exp_id)
            return exp_id
        except MlflowException as exc:
            # Concurrent creation: re-fetch.
            exp = client.get_experiment_by_name(experiment_name)
            if exp is None:
                raise MLflowConfigError(
                    f"could not create or fetch experiment {experiment_name!r}: {exc}"
                ) from exc
    if exp.lifecycle_stage == "deleted":
        client.restore_experiment(exp.experiment_id)
        print("restored soft-deleted experiment", experiment_name)
    return exp.experiment_id


def get_or_create_run(
    client: Any,
    experiment_id: str,
    run_name: str,
    run_id_from_env: bool = True,
) -> tuple[str, bool]:
    """Return (run_id, reused). Reuses the platform-injected run when present.

    ``MLFLOW_RUN_ID`` in the environment means the platform (or a previous
    component in the same pipeline execution) already created the run; reusing
    it prevents duplicate MLflow runs for one pipeline execution.
    """
    existing = os.environ.get(ENV_RUN_ID) if run_id_from_env else None
    if existing:
        try:
            client.get_run(existing)
            print("reusing platform-injected MLflow run", existing)
            return existing, True
        except Exception:
            print('WARNING:',
                "MLFLOW_RUN_ID=%s is set but unreachable; creating a new run", existing
            )
    run = client.create_run(experiment_id, run_name=run_name)
    print("created MLflow run", run.info.run_id, "(experiment %s)" % experiment_id)
    return run.info.run_id, False


def log_params_safe(client: Any, run_id: str, params: dict) -> None:
    """Log parameters, truncating over-long values instead of failing the run.

    MLflow caps individual parameter values (default 6000 chars); hyperparameter
    dicts never approach that, but join them defensively anyway.
    """
    for key, value in params.items():
        text = value if isinstance(value, str) else str(value)
        if len(text) > 500:
            text = text[:497] + "..."
        try:
            client.log_param(run_id, key, text)
        except Exception as exc:
            print('WARNING:',"failed to log param %s: %s", key, exc)


def log_metrics_safe(client: Any, run_id: str, metrics: dict) -> None:
    """Log metrics; individual failures are logged, never raised."""
    for key, value in metrics.items():
        try:
            client.log_metric(run_id, key, float(value))
        except (TypeError, ValueError) as exc:
            print('WARNING:',"failed to log metric %s=%r: %s", key, value, exc)


def set_tags_safe(client: Any, run_id: str, tags: dict) -> None:
    """Set run tags; individual failures are logged, never raised."""
    for key, value in tags.items():
        try:
            client.set_tag(run_id, key, str(value))
        except Exception as exc:
            print('WARNING:',"failed to set tag %s: %s", key, exc)


def log_artifact_safe(client: Any, run_id: str, local_path: str, artifact_path: Optional[str] = None) -> None:
    """Upload one artifact to the run; failures are logged, never raised."""
    try:
        client.log_artifact(run_id, local_path, artifact_path)
    except Exception as exc:
        print('WARNING:',"failed to log artifact %s: %s", local_path, exc)


def log_dict_safe(client: Any, run_id: str, payload: dict, artifact_file: str) -> None:
    """Write a dict as a JSON artifact on the run."""
    import json
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
        json.dump(payload, tmp, indent=2, default=str)
        tmp_path = tmp.name
    try:
        client.log_artifact(run_id, tmp_path, artifact_file)
    except Exception as exc:
        print('WARNING:',"failed to log dict artifact %s: %s", artifact_file, exc)
    finally:
        os.unlink(tmp_path)


class ModelRegistrationError(RuntimeError):
    """Raised when a model version cannot be registered in the MLflow registry."""


def register_model_version(
    client: Any,
    model_name: str,
    source_uri: str,
    run_id: str,
    tags: dict,
    description: str,
    await_creation: bool = True,
    await_timeout_s: int = 300,
) -> tuple[str, str]:
    """Register *source_uri* as a new version of *model_name*.

    Creates the registered model when absent. Tags are attached to the version;
    the description is stored as the model version description. When
    *await_creation* is set, polls until the version leaves ``PENDING_REGISTRATION``
    (the artifact must be readable by the registry backend).

    Returns ``(name, version)``.
    """
    from mlflow.exceptions import MlflowException

    try:
        client.create_registered_model(model_name)
        print("created registered model", model_name)
    except MlflowException:
        print("registered model already exists:", model_name)

    try:
        mv = client.create_model_version(
            name=model_name,
            source=source_uri,
            run_id=run_id,
            tags=tags,
            description=description,
        )
    except MlflowException as exc:
        raise ModelRegistrationError(
            f"failed to create model version for {model_name!r} from {source_uri!r}: {exc}"
        ) from exc

    if await_creation:
        deadline = time.monotonic() + await_timeout_s
        while time.monotonic() < deadline:
            mv = client.get_model_version(model_name, mv.version)
            if mv.status == "READY":
                break
            if mv.status in ("FAILED_REGISTRATION",):
                raise ModelRegistrationError(
                    f"model version {model_name} v{mv.version} registration FAILED "
                    f"(source {source_uri!r} may be unreadable by the registry backend)."
                )
            time.sleep(2)
        else:
            raise ModelRegistrationError(
                f"model version {model_name} v{mv.version} still not READY after "
                f"{await_timeout_s}s (status {mv.status})."
            )
    print("registered", model_name, "v%s (run %s)" % (mv.version, run_id))
    return model_name, str(mv.version)


def run_uri(client: Any, run_id: str) -> str:
    """Return the runs:/ URI for a run's root artifact directory."""
    return f"runs:/{run_id}"
