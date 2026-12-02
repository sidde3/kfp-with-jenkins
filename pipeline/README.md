# Iris MLOps pipeline (Jenkins)

Trains a model with Kubeflow Pipelines, registers it in MLflow, stages it on a PVC and deploys it with KServe, then smoke-tests it.

## Layout

| File (in `pipeline/`) | Purpose |
|---|---|
| `Jenkinsfile` | One Jenkins stage per phase |
| `run_all.sh` | The logic; each phase can also be run by hand |
| `properties.json` | All settings (training params, model/ISVC/PVC names) |
| `iris_pipeline.yaml`, `download_model_to_pvc_pipeline.yaml` | Compiled KFP pipelines |
| `pvc-onnx-model.yaml`, `kserve-inferenceservice.yaml` | PVC and KServe manifests (templates) |

## Phases

0 Preflight checks · 1-3 Upload, run and poll training · 4 Record registered model version · 5 Create PVC · 6 Stage model on PVC · 7 Deploy InferenceService · 8 Smoke test (`oc port-forward`)

## Naming

`deployment.isvc_name` and `deployment.pvc_name` are used as is. If one already exists, the model version is appended (`<name>-<version>`), so a running model and its RWO PVC are never touched.

## Run

- **Jenkins:** *Build Now* on the `jenkins-mlops-pipeline` job. Needs the Jenkins credential `jenkins-ocp-token` (username/password; the password is an OpenShift token).
- **Manually:** `oc login ...`, then `cd pipeline && ./run_all.sh` (all phases) or `./run_all.sh 0` (preflight only). Needs `oc`, `jq`, `curl`.

## Prerequisites

- Namespace `proj-onnx-model` with a DataSciencePipelinesApplication and MLflow.
- ServiceAccount `pipeline-runner-dspa` bound to ClusterRole `mlflow-operator-mlflow-integration` (to register models).
- Token with rights to patch `inferenceservice-config` in `redhat-ods-applications` (phase 7).
