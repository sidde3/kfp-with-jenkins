#!/usr/bin/env bash
# =============================================================================
# run_all.sh - end-to-end MLOps workflow driver
#
# Stitches the model-training and model-deployment pipelines together:
#
#   1. Upload src/pipeline/model-training/iris_pipeline.yaml  (name: iris-model-training)
#   2. Trigger a run, reading parameters from properties.json (.training)
#   3. Poll per-task status until every task SUCCEEDs
#   4. Read the newly registered model VERSION from the MLflow registry
#      and write it into properties.json (.deployment.model_version)
#      - deployment.model_name MUST equal training.registered_model_name
#   5. Create the PVC from model-deployment/pvc-onnx-model.yaml
#   6. Upload + run model-deployment/download_model_to_pvc_pipeline.yaml
#      (stages the OVMS layout on the PVC from the registry version above)
#   7. Apply the KServe manifest (ServingRuntime + InferenceService)
#   8. Run an inference smoke test against the predictor
#
# Usage:  ./run_all.sh            (full workflow)
#         ./run_all.sh 1 2 3      (only selected phases)
# =============================================================================
set -euo pipefail

# project root = dir holding properties.json (script dir, or its parent if kept in scripts/)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$_HERE/properties.json" ]]; then ROOT="$_HERE"; else ROOT="$(dirname "$_HERE")"; fi
PROPS="$ROOT/properties.json"
MD="$ROOT/src/pipeline/model_deployment"
MT="$ROOT/src/pipeline/model_training"

# ---------------------------------------------------------------- environment
# NS / TOKEN / MLFLOW_URI can be injected by Jenkins; defaults keep local use working.
export NS="${NS:-proj-onnx-model}"
export TOKEN="${TOKEN:-$(oc whoami -t)}"
export KFP_HOST="https://$(oc get route ds-pipeline-dspa -n $NS -o jsonpath='{.spec.host}')"
export API="$KFP_HOST/apis/v2beta1"
export MLFLOW_URI="${MLFLOW_URI:-https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow}"

jq_get() { jq -r "$1" "$PROPS"; }
# jq_set [--arg k v ...] FILTER  (all args are forwarded to jq)
jq_set() { jq "$@" "$PROPS" > "$PROPS.tmp" && mv "$PROPS.tmp" "$PROPS"; }

api_get()  { curl -sk -H "Authorization: Bearer $TOKEN" "$API$1"; }
api_post() { curl -sk -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" "$API$1" -d "$2"; }

# upload_or_get_pipeline NAME YAML -> echoes pipeline_id (reuses existing pipeline)
upload_pipeline() {
  local name="$1" yaml="$2" existing
  existing=$(api_get "/pipelines" 2>/dev/null | jq -r --arg n "$name" \
      '.pipelines[]? | select(.display_name==$n) | .pipeline_id' | head -1 || true)
  if [[ -n "${existing:-}" ]]; then
    echo "$existing"
    return
  fi
  curl -sk -X POST -H "Authorization: Bearer $TOKEN" \
    -F "uploadfile=@${yaml};type=application/x-yaml" \
    "$API/pipelines/upload?name=${name}&namespace=${NS}" | jq -r '.pipeline_id'
}

poll_run() {
  local run_id="$1" state tasks
  echo "--- polling run $run_id"
  while :; do
    local json
    json=$(api_get "/runs/$run_id")
    state=$(echo "$json" | jq -r '.state')
    tasks=$(echo "$json" | jq -r '.run_details.task_details[]
              | [.display_name, .task_id, (.state // "NO_STATE")] | @tsv' |
            column -t | grep -vE '^(root|iris-kfp|executor|.*-driver) ' || true)
    echo "$tasks"
    case "$state" in
      SUCCEEDED) echo "--- run SUCCEEDED"; return 0 ;;
      FAILED)    echo "--- run FAILED"; return 1 ;;
    esac
    sleep 30
  done
}

phase_train() {
  echo "=== PHASE 1-3: upload training pipeline, run, poll ==="
  local pid rid
  pid=$(upload_pipeline "iris-model-training" "$MT/iris_pipeline.yaml")
  echo "pipeline_id: $pid"

  local versions
  versions=$(api_get "/pipelines/$pid/versions")
  local pver
  pver=$(echo "$versions" | jq -r '.pipeline_versions[0].pipeline_version_id')

  # build runtime parameters from properties.json (.training)
  local params
  params=$(jq -c '.training' "$PROPS")

  local run
  run=$(api_post "/runs" "$(jq -n \
      --arg name "iris-training-$(date +%s)" \
      --arg pid "$pid" --arg pver "$pver" \
      --argjson params "$params" \
      '{display_name: $name,
        pipeline_version_reference: {pipeline_id: $pid, pipeline_version_id: $pver},
        runtime_config: {parameters: $params}}')")
  rid=$(echo "$run" | jq -r '.run_id')
  echo "training run: $rid"
  echo "$rid" > /tmp/train_run_id

  poll_run "$rid"
  echo "$rid" > "$ROOT/.last_training_run_id"
}

phase_record_version() {
  echo "=== PHASE 4: record the registered model version in properties.json ==="
  local model_name run_id version
  model_name=$(jq_get '.modelName')
  run_id=$(cat "$ROOT/.last_training_run_id")

  # The MLflow run_id on a model version is an MLflow id, NOT the KFP run id, so they
  # can never match. Instead: take the newest registered version created at/after the
  # moment THIS KFP training run started.
  local started_ms
  started_ms=$(api_get "/runs/$run_id" | jq -r '
      (.created_at // empty) | sub("\\.[0-9]+"; "") | fromdateiso8601 * 1000')
  if [[ -z "$started_ms" ]]; then
    echo "ERROR: could not read start time of KFP run $run_id"; return 1
  fi
  version=$(curl -sk -G -H "Authorization: Bearer $TOKEN" \
      -H "X-MLFLOW-WORKSPACE: $NS" \
      --data-urlencode "filter=name='${model_name}'" --data-urlencode "max_results=200" \
      "$MLFLOW_URI/api/2.0/mlflow/model-versions/search" \
    | jq -r --argjson t "$started_ms" '
        [.model_versions[]? | select((.creation_timestamp|tonumber) >= $t)
         | .version | tonumber] | max // empty')
  if [[ -z "$version" ]]; then
    echo "ERROR: no version of '$model_name' registered since run $run_id started"; return 1
  fi
  echo "registered version for run $run_id: $version"

  jq_set --arg v "$version" '.deployment.model_version = $v'
  # the deployment pipeline downloads the SAME registry name (modelName);
  # deployment.model_name / isvc_name (OVMS service names) are NOT touched -
  # they are independent service names configured in properties.json.
  jq_set --arg n "$model_name" '.deployment.registered_model_name = $n'
  echo "properties.json updated: .deployment.model_version=$version"
}

phase_pvc() {
  echo "=== PHASE 5: create the PVC ==="
  local size sc
  size=$(jq_get '.deployment.pvc_size')
  sc=$(jq_get '.deployment.storage_class')
  sed -e "s|namespace: proj-onnx-model.*|namespace: $NS|" \
      -e "s|^  name: onnx-model-storage.*|  name: $(jq_get '.deployment.pvc_name')|" \
      -e "s|storage: 2Gi.*|storage: $size|" \
      -e "s|storageClassName: gp3-csi.*|storageClassName: $sc|" \
      "$MD/pvc-onnx-model.yaml" | oc apply -n "$NS" -f - >/dev/null
  # With volumeBindingMode=WaitForFirstConsumer (e.g. gp3-csi) the PVC stays Pending until
  # a pod mounts it - phase 6 is that first consumer - so waiting for Bound here would hang.
  local mode pvc
  pvc=$(jq_get '.deployment.pvc_name')
  mode=$(oc get storageclass "$sc" -o jsonpath='{.volumeBindingMode}' 2>/dev/null || true)
  if [[ "$mode" == "WaitForFirstConsumer" ]]; then
    echo "PVC $pvc created (storage class $sc is WaitForFirstConsumer: it binds when phase 6 mounts it)"
  else
    oc wait --for=jsonpath='{.status.phase}'=Bound "pvc/$pvc" -n "$NS" --timeout=120s
    echo "PVC bound"
  fi
}

phase_stage_model() {
  echo "=== PHASE 6: run the download-model-to-PVC pipeline ==="
  local pid rid pver params run
  pid=$(upload_pipeline "mlflow-to-pvc-downloader" "$MD/download_model_to_pvc_pipeline.yaml")
  pver=$(api_get "/pipelines/$pid/versions" | jq -r '.pipeline_versions[0].pipeline_version_id')

  # parameters: .deployment (registry name/version/subpath/pvc/etc.)
  params=$(jq -c \
      '{tracking_uri: $uri,
        registered_model_name: .deployment.registered_model_name,
        model_version: .deployment.model_version,
        onnx_artifact_subpath: .deployment.onnx_artifact_subpath,
        model_name: .deployment.model_name,
        version_dir: .deployment.version_dir,
        pvc_name: .deployment.pvc_name}' \
      --arg uri "$MLFLOW_URI" "$PROPS")

  run=$(api_post "/runs" "$(jq -n \
      --arg name "mlflow-to-pvc-$(date +%s)" \
      --arg pid "$pid" --arg pver "$pver" \
      --argjson params "$params" \
      '{display_name: $name,
        pipeline_version_reference: {pipeline_id: $pid, pipeline_version_id: $pver},
        runtime_config: {parameters: $params}}')")
  rid=$(echo "$run" | jq -r '.run_id')
  echo "staging run: $rid"
  poll_run "$rid"
}

phase_deploy() {
  echo "=== PHASE 7: apply KServe ServingRuntime + InferenceService ==="
  # enablePVC window: patch the KServe config, then apply immediately (the
  # operator reverts the CM later; the ISVC is validated in this window).
  # ConfigMap data values must be STRINGS: re-encode the modified JSON with tojson
  # (splicing it in as a JSON object makes the API reject the patch).
  local patch
  patch=$(oc get cm inferenceservice-config -n redhat-ods-applications \
      -o jsonpath='{.data.storageInitializer}' \
    | jq -c '{data: {storageInitializer: (. + {enablePVC: true} | tojson)}}')
  oc patch cm inferenceservice-config -n redhat-ods-applications \
      --type=merge -p "$patch" >/dev/null
  oc apply -n "$NS" -f "$MD/kserve-rawdeployment-my-onnx-model.yaml" >/dev/null

  echo "waiting for InferenceService Ready..."
  local i=0
  until oc get isvc "$(jq_get '.deployment.isvc_name')" -n "$NS" \
        -o jsonpath='{.status.conditions[*].type}' 2>/dev/null | grep -q Ready; do
    i=$((i+1)); [[ $i -gt 40 ]] && { echo "ISVC not Ready after 200s"; return 1; }
    sleep 5
  done
  echo "InferenceService Ready"
}

phase_infer() {
  echo "=== PHASE 8: inference smoke test ==="
  local isvc model_name
  isvc=$(jq_get '.deployment.isvc_name')
  model_name=$(jq_get '.deployment.model_name')
  local pod="infer-smoke-$(date +%s)"
  cat <<EOF | oc apply -n "$NS" -f - >/dev/null
apiVersion: v1
kind: Pod
metadata:
  name: $pod
spec:
  serviceAccountName: pipeline-runner-dspa
  restartPolicy: Never
  containers:
  - name: infer
    image: curlimages/curl:latest
    command: ["sh","-c"]
    args:
    - |
      curl -s -m 15 -X POST http://$isvc-predictor.$NS.svc.cluster.local:8888/v2/models/$model_name/infer \
        -H "Content-Type: application/json" \
        -d '{"inputs":[{"name":"float_input","shape":[3,4],"datatype":"FP32","data":[5.1,3.5,1.4,0.2,6.7,3.0,5.2,2.3,5.9,3.0,4.2,1.5]}]}'
  restartPolicy: Never
EOF
  oc wait --for=jsonpath='{.status.phase}'=Succeeded "pod/$pod" -n "$NS" --timeout=180s
  echo "--- inference response:"
  oc logs "$pod" -n "$NS"
  # expected labels for the smoke rows: 0 (setosa), 2 (virginica), 1 (versicolor)
  oc logs "$pod" -n "$NS" | grep -q '"data": \[0, 2, 1\]' \
      && echo "--- smoke test PASSED" \
      || { echo "--- smoke test UNEXPECTED output"; return 1; }
  oc delete pod "$pod" -n "$NS" --grace-period=0 --force >/dev/null 2>&1 || true
}

# ---------------------------------------------------------------- preflight
# Phase 0: validate config consistency + cluster prerequisites BEFORE the (slow) training
# run, so a bad name / missing permission fails in seconds with a clear message.
phase_preflight() {
  echo "=== PHASE 0: preflight checks ==="
  local fail=0
  ok()  { echo "  [ok]   $*"; }
  bad() { echo "  [FAIL] $*"; fail=1; }

  # --- properties.json: required keys present
  local k
  for k in modelName training.registered_model_name deployment.registered_model_name \
           deployment.model_name deployment.isvc_name deployment.pvc_name deployment.pvc_size \
           deployment.storage_class deployment.onnx_artifact_subpath deployment.version_dir; do
    if [[ -n "$(jq -r ".$k // empty" "$PROPS")" ]]; then :; else bad "properties.json: '$k' is missing/empty"; fi
  done

  # --- registry model name must be the same everywhere
  local mn tn dn
  mn=$(jq_get '.modelName'); tn=$(jq_get '.training.registered_model_name'); dn=$(jq_get '.deployment.registered_model_name // ""')
  if [[ "$mn" == "$tn" ]]; then ok "modelName == training.registered_model_name ($mn)"
  else bad "modelName ($mn) != training.registered_model_name ($tn): phase 4 would look up the wrong model"; fi
  [[ -z "$dn" || "$dn" == "$mn" ]] || bad "deployment.registered_model_name ($dn) != modelName ($mn)"

  # --- ISVC manifest vs properties.json (names must line up or phase 7/8 wait on / call the wrong thing)
  local mf="$MD/kserve-rawdeployment-my-onnx-model.yaml" isvc name uri isvc_prop model_prop pvc_prop mns
  isvc_prop=$(jq_get '.deployment.isvc_name'); model_prop=$(jq_get '.deployment.model_name'); pvc_prop=$(jq_get '.deployment.pvc_name')
  if [[ ! -f "$mf" ]]; then bad "missing $mf"
  else
    isvc=$(oc create --dry-run=client -f "$mf" -o json 2>/dev/null \
      | jq -c '[(if .kind=="List" then .items[] else . end) | select(.kind=="InferenceService")][0]')
    name=$(echo "$isvc" | jq -r '.metadata.name // empty')
    uri=$(echo "$isvc" | jq -r '.spec.predictor.model.storageUri // empty')
    mns=$(echo "$isvc" | jq -r '.metadata.namespace // empty')
    [[ -n "$name" ]] || bad "no InferenceService found in $mf"
    [[ "$name" == "$isvc_prop" ]] && ok "InferenceService name '$name' == deployment.isvc_name" \
      || bad "manifest InferenceService name is '$name' but deployment.isvc_name is '$isvc_prop' (phase 7 would wait forever)"
    [[ "$model_prop" == "$isvc_prop" ]] && ok "deployment.model_name == isvc_name ($model_prop; OVMS serves the model under the service name)" \
      || bad "deployment.model_name ('$model_prop') != deployment.isvc_name ('$isvc_prop'): OVMS uses --model_name={{.Name}}, so staging dir, URL and service name must all match"
    [[ "$uri" == "pvc://$pvc_prop/$model_prop" ]] && ok "storageUri '$uri' matches pvc_name/model_name" \
      || bad "manifest storageUri is '$uri' but properties imply 'pvc://$pvc_prop/$model_prop'"
    [[ "$mns" == "$NS" ]] && ok "manifest namespace == $NS" || bad "manifest namespace is '$mns', expected '$NS'"
  fi

  # --- input files
  local f
  for f in "$MT/iris_pipeline.yaml" "$MD/download_model_to_pvc_pipeline.yaml" "$MD/pvc-onnx-model.yaml"; do
    [[ -f "$f" ]] && ok "found ${f#$ROOT/}" || bad "missing ${f#$ROOT/}"
  done

  # --- cluster: login, namespace, DSPA route, KFP + MLflow reachable
  oc whoami >/dev/null 2>&1 && ok "oc logged in as $(oc whoami)" || bad "oc is not logged in"
  oc get ns "$NS" >/dev/null 2>&1 && ok "namespace $NS exists" || bad "namespace $NS not found"
  local code
  code=$(curl -sk -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOKEN" "$API/pipelines?page_size=1" || true)
  [[ "$code" == "200" ]] && ok "KFP API reachable ($KFP_HOST)" || bad "KFP API returned HTTP $code ($KFP_HOST)"
  code=$(curl -sk -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOKEN" -H "X-MLFLOW-WORKSPACE: $NS" \
        "$MLFLOW_URI/api/2.0/mlflow/experiments/search?max_results=1" || true)
  [[ "$code" == "200" ]] && ok "MLflow reachable ($MLFLOW_URI)" || bad "MLflow returned HTTP $code ($MLFLOW_URI)"

  # --- cluster: the pipeline pods' service account must be allowed to log AND register models
  local sa="system:serviceaccount:$NS:pipeline-runner-dspa" res allowed
  if oc get sa pipeline-runner-dspa -n "$NS" >/dev/null 2>&1; then
    ok "ServiceAccount pipeline-runner-dspa exists"
    for res in experiments registeredmodels; do
      allowed=$(printf '{"apiVersion":"authorization.k8s.io/v1","kind":"SubjectAccessReview","spec":{"user":"%s","resourceAttributes":{"group":"mlflow.kubeflow.org","resource":"%s","verb":"create","namespace":"%s"}}}' \
          "$sa" "$res" "$NS" | oc create -f - -o jsonpath='{.status.allowed}' 2>/dev/null || true)
      [[ "$allowed" == "true" ]] && ok "pipeline-runner-dspa may create MLflow $res" \
        || bad "pipeline-runner-dspa may NOT create MLflow $res (bind ClusterRole mlflow-operator-mlflow-integration to it in $NS)"
    done
  else bad "ServiceAccount pipeline-runner-dspa not found in $NS"; fi

  # --- cluster: storage class + KServe config patch rights
  local sc; sc=$(jq_get '.deployment.storage_class')
  oc get storageclass "$sc" >/dev/null 2>&1 && ok "storage class $sc exists" || bad "storage class $sc not found"
  oc auth can-i patch configmap/inferenceservice-config -n redhat-ods-applications >/dev/null 2>&1 \
    && ok "may patch inferenceservice-config (phase 7)" || bad "may NOT patch configmap inferenceservice-config in redhat-ods-applications (phase 7 needs it)"

  if [[ $fail -ne 0 ]]; then echo "=== PREFLIGHT FAILED - fix the [FAIL] items above before running ==="; return 1; fi
  echo "=== preflight passed ==="
}

# ---------------------------------------------------------------- main
PHASES=(${@:-0 1 2 3 4 5 6 7 8})
for p in "${PHASES[@]}"; do
  case "$p" in
    0)     phase_preflight ;;
    1|2|3) phase_train ;;
    4)     phase_record_version ;;
    5)     phase_pvc ;;
    6)     phase_stage_model ;;
    7)     phase_deploy ;;
    8)     phase_infer ;;
    *)     echo "unknown phase $p"; exit 2 ;;
  esac
done
echo "=== workflow complete ==="
