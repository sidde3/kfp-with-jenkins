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

# ---------------------------------------------------------------- deployment names
# Names for the ISVC and PVC come from properties.json (.deployment.isvc_name / .pvc_name).
# If a resource with that name already exists (a model is running on it; the PVC is RWO and
# already mounted), the name is suffixed with the model version: <base>-<version>, and if even
# that exists, <base>-<version>-2, -3 ... The result is resolved ONCE in phase 5 and stored in
# $STATE so phases 5-8 use identical names.
STATE="$ROOT/.deploy_state.json"

# res_exists KIND NAME : rc 0 = exists, rc 1 = absent. Any OTHER error aborts - an API/auth
# failure must never be mistaken for "name is free".
res_exists() {
  local out
  if out=$(oc get "$1" "$2" -n "$NS" -o name 2>&1); then return 0; fi
  if grep -qiE 'NotFound|not found' <<<"$out"; then return 1; fi
  echo "ERROR: cannot check $1/$2 in $NS: $out" >&2
  exit 2
}

# free_name KIND BASE VERSION -> first unused of: BASE, BASE-V, BASE-V-2, BASE-V-3, ...
free_name() {
  local kind="$1" base="$2" v="$3" cand="$2" n=1
  while :; do
    if ! res_exists "$kind" "$cand"; then echo "$cand"; return 0; fi
    n=$((n+1))
    [[ $n -gt 30 ]] && { echo "ERROR: no free name found for $kind $base" >&2; return 1; }
    if [[ $n -eq 2 ]]; then cand="$base-$v"; else cand="$base-$v-$((n-1))"; fi
  done
}

names_key() { echo "$NS|$(jq_get '.deployment.model_version')|$(jq_get '.deployment.isvc_name')|$(jq_get '.deployment.pvc_name')"; }

resolve_names() {
  local v ib pb isvc pvc
  v=$(jq_get '.deployment.model_version'); ib=$(jq_get '.deployment.isvc_name'); pb=$(jq_get '.deployment.pvc_name')
  if [[ -z "$v" || "$v" == "null" ]]; then echo "ERROR: deployment.model_version is empty - run phase 4 first" >&2; return 1; fi
  # same version + same base names + same namespace => reuse (keeps re-runs of a phase idempotent)
  if [[ -f "$STATE" && "$(jq -r '.key // empty' "$STATE")" == "$(names_key)" ]]; then return 0; fi
  isvc=$(free_name inferenceservices.serving.kserve.io "$ib" "$v") || return 1
  pvc=$(free_name pvc "$pb" "$v") || return 1
  jq -n --arg key "$(names_key)" --arg v "$v" --arg isvc "$isvc" --arg pvc "$pvc" \
      '{key:$key, model_version:$v, isvc:$isvc, pvc:$pvc}' > "$STATE"
}

# phases 6-8 must use the names phase 5 resolved for THIS version
require_names() {
  if [[ ! -f "$STATE" || "$(jq -r '.key // empty' "$STATE")" != "$(names_key)" ]]; then
    echo "ERROR: deployment names not resolved for this model version - run phase 5 first" >&2; return 1
  fi
}
state_get() { jq -r ".$1" "$STATE"; }

# render_isvc_manifest ISVC PVC DIR -> v1 List (ServingRuntime + InferenceService) on stdout,
# with namespace, ISVC name/display-name and storageUri filled in from properties.json/state.
render_isvc_manifest() {
  oc create --dry-run=client -f "$MD/kserve-rawdeployment-my-onnx-model.yaml" -o json 2>/dev/null \
    | jq -cs --arg ns "$NS" --arg isvc "$1" --arg pvc "$2" --arg dir "$3" '
        [ .[] | (if .kind=="List" then .items[] else . end)
          | .metadata.namespace = $ns
          | if .kind=="InferenceService" then
              .metadata.name = $isvc
              | .metadata.annotations["openshift.io/display-name"] = $isvc
              | .spec.predictor.model.storageUri = "pvc://\($pvc)/\($dir)"
            else . end ]
        | {apiVersion:"v1", kind:"List", items: .}'
}

phase_names() {   # debugging aid: show what phase 5 would resolve
  resolve_names && jq . "$STATE"
}

phase_pvc() {
  echo "=== PHASE 5: create the PVC ==="
  resolve_names || return 1
  local size sc pvc isvc mode
  size=$(jq_get '.deployment.pvc_size'); sc=$(jq_get '.deployment.storage_class')
  pvc=$(state_get pvc); isvc=$(state_get isvc)
  echo "resolved names for model version $(jq_get '.deployment.model_version'):"
  echo "  InferenceService: $isvc   (base '$(jq_get '.deployment.isvc_name')')"
  echo "  PVC:              $pvc   (base '$(jq_get '.deployment.pvc_name')')"
  sed -e "s|namespace: proj-onnx-model.*|namespace: $NS|" \
      -e "s|^  name: onnx-model-storage.*|  name: $pvc|" \
      -e "s|storage: 2Gi.*|storage: $size|" \
      -e "s|storageClassName: gp3-csi.*|storageClassName: $sc|" \
      "$MD/pvc-onnx-model.yaml" | oc apply -n "$NS" -f - >/dev/null
  # With volumeBindingMode=WaitForFirstConsumer (e.g. gp3-csi) the PVC stays Pending until
  # a pod mounts it - phase 6 is that first consumer - so waiting for Bound here would hang.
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
  require_names || return 1
  local pid rid pver params run pvc
  pvc=$(state_get pvc)
  echo "staging model into PVC $pvc (folder '$(jq_get '.deployment.model_name')')"
  pid=$(upload_pipeline "mlflow-to-pvc-downloader" "$MD/download_model_to_pvc_pipeline.yaml")
  pver=$(api_get "/pipelines/$pid/versions" | jq -r '.pipeline_versions[0].pipeline_version_id')

  # parameters: .deployment (registry name/version/subpath/etc.); the PVC is the resolved one
  params=$(jq -c \
      '{tracking_uri: $uri,
        registered_model_name: .deployment.registered_model_name,
        model_version: .deployment.model_version,
        onnx_artifact_subpath: .deployment.onnx_artifact_subpath,
        model_name: .deployment.model_name,
        version_dir: .deployment.version_dir,
        pvc_name: $pvc}' \
      --arg uri "$MLFLOW_URI" --arg pvc "$pvc" "$PROPS")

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
  require_names || return 1
  local isvc pvc dir rendered patch
  isvc=$(state_get isvc); pvc=$(state_get pvc); dir=$(jq_get '.deployment.model_name')
  echo "InferenceService '$isvc'  <-  pvc://$pvc/$dir"

  # render first: fail fast, before touching any cluster config
  rendered=$(render_isvc_manifest "$isvc" "$pvc" "$dir")
  if [[ "$(echo "$rendered" | jq -r '[.items[].kind] | sort | join(",")' 2>/dev/null)" != "InferenceService,ServingRuntime" ]]; then
    echo "ERROR: could not render ServingRuntime + InferenceService from $MD/kserve-rawdeployment-my-onnx-model.yaml"; return 1
  fi

  # enablePVC window: patch the KServe config, then apply immediately (the operator reverts
  # the CM later; the ISVC is validated in this window).
  # ConfigMap data values must be STRINGS: re-encode the modified JSON with tojson.
  patch=$(oc get cm inferenceservice-config -n redhat-ods-applications \
      -o jsonpath='{.data.storageInitializer}' \
    | jq -c '{data: {storageInitializer: (. + {enablePVC: true} | tojson)}}')
  oc patch cm inferenceservice-config -n redhat-ods-applications --type=merge -p "$patch" >/dev/null
  echo "$rendered" | oc apply -f - >/dev/null

  echo "waiting for InferenceService $isvc to be Ready (status, not just condition name)..."
  if ! oc wait --for=condition=Ready "inferenceservice/$isvc" -n "$NS" --timeout=300s; then
    echo "--- InferenceService did not become Ready; diagnostics:"
    oc get inferenceservice "$isvc" -n "$NS" \
       -o jsonpath='{range .status.conditions[*]}{.type}={.status} {.reason} {.message}{"\n"}{end}' || true
    oc get pods -n "$NS" 2>/dev/null | grep -E "NAME|$isvc" || true
    return 1
  fi
  echo "InferenceService $isvc Ready"
}

phase_infer() {
  echo "=== PHASE 8: inference smoke test ==="
  require_names || return 1
  local isvc pod ph i
  isvc=$(state_get isvc)
  pod="infer-smoke-$(date +%s)"
  # OVMS serves the model under the InferenceService name (--model_name={{.Name}}), so the
  # URL uses $isvc. The pod retries because the model may still be loading right after Ready.
  cat <<POD_EOF | oc apply -n "$NS" -f - >/dev/null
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
      for i in 1 2 3 4 5 6; do
        out=\$(curl -s -m 15 -X POST http://$isvc-predictor.$NS.svc.cluster.local:8888/v2/models/$isvc/infer \\
          -H "Content-Type: application/json" \\
          -d '{"inputs":[{"name":"float_input","shape":[3,4],"datatype":"FP32","data":[5.1,3.5,1.4,0.2,6.7,3.0,5.2,2.3,5.9,3.0,4.2,1.5]}]}')
        case "\$out" in *'"outputs"'*) break;; esac
        echo "attempt \$i: no valid response yet" >&2; sleep 10
      done
      echo "\$out"
      case "\$out" in *'"outputs"'*) exit 0;; *) exit 1;; esac
POD_EOF
  for i in $(seq 1 60); do
    ph=$(oc get pod "$pod" -n "$NS" -o jsonpath='{.status.phase}' 2>/dev/null || true)
    [[ "$ph" == "Succeeded" || "$ph" == "Failed" ]] && break
    sleep 5
  done
  echo "--- inference response (pod phase: ${ph:-unknown}):"
  oc logs "$pod" -n "$NS" 2>&1 | tee "/tmp/$pod.log"
  oc delete pod "$pod" -n "$NS" --wait=false >/dev/null 2>&1 || true
  # expected labels for the smoke rows: 0 (setosa), 2 (virginica), 1 (versicolor)
  if grep -q '"data": \[0, 2, 1\]' "/tmp/$pod.log"; then
    echo "--- smoke test PASSED"; rm -f "/tmp/$pod.log"
  else
    echo "--- smoke test FAILED (unexpected or missing output)"; rm -f "/tmp/$pod.log"; return 1
  fi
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

  # --- deployment names: valid Kubernetes names, with room for the version suffix
  local nm
  for nm in isvc_name pvc_name; do
    local val; val=$(jq_get ".deployment.$nm")
    if [[ "$val" =~ ^[a-z0-9]([-a-z0-9]*[a-z0-9])?$ && ${#val} -le 40 ]]; then ok "deployment.$nm '$val' is a valid name"
    else bad "deployment.$nm '$val' must be lowercase alphanumerics/'-' (DNS-1123) and <= 40 chars (room for '-<version>' and '-predictor')"; fi
  done
  local md; md=$(jq_get '.deployment.model_name')
  [[ "$md" =~ ^[A-Za-z0-9._-]+$ ]] && ok "deployment.model_name '$md' = folder on the PVC (OVMS serves the model under the ISVC name)" \
    || bad "deployment.model_name '$md' must be a plain folder name"

  # --- what will happen with the names on THIS cluster right now (version is appended on a clash)
  local b
  for nm in "inferenceservices.serving.kserve.io:isvc_name" "pvc:pvc_name"; do
    b=$(jq_get ".deployment.${nm#*:}")
    if res_exists "${nm%%:*}" "$b"; then ok "'$b' already exists -> will be deployed as '$b-<model version>'"
    else ok "'$b' is free -> will be used as is"; fi
  done

  # --- manifest renders into ServingRuntime + InferenceService, and the ISVC's runtime exists in it
  local mf="$MD/kserve-rawdeployment-my-onnx-model.yaml" rendered rt
  if [[ ! -f "$mf" ]]; then bad "missing $mf"
  else
    rendered=$(render_isvc_manifest "preflight-isvc" "preflight-pvc" "$md" 2>/dev/null || true)
    if [[ "$(echo "$rendered" | jq -r '[.items[].kind] | sort | join(",")' 2>/dev/null)" == "InferenceService,ServingRuntime" ]]; then
      ok "manifest renders (ServingRuntime + InferenceService; name, namespace, storageUri injected)"
      rt=$(echo "$rendered" | jq -r '.items[] | select(.kind=="InferenceService") | .spec.predictor.model.runtime')
      echo "$rendered" | jq -e --arg rt "$rt" '.items[] | select(.kind=="ServingRuntime" and .metadata.name==$rt)' >/dev/null 2>&1 \
        && ok "InferenceService runtime '$rt' is defined in the manifest" || bad "InferenceService runtime '$rt' is not defined in the manifest"
    else bad "could not render ServingRuntime + InferenceService from $mf"; fi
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
    names) phase_names ;;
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
