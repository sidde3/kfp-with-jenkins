// =============================================================================
// Jenkinsfile - Iris MLOps end-to-end workflow, mirroring pipeline.groovy
//
// IMPORTANT:
//   * This Jenkinsfile is fully self-contained: it does NOT call
//     scripts/run_all.sh or pipeline.groovy. Those remain separate,
//     standalone tools for running the same workflow by hand from a
//     terminal; this file re-implements the identical phase functions
//     (names, logic, bug fixes) directly as Groovy/bash so it has no
//     dependency on either script being present in the Jenkins workspace.
//   * Only 5 input files are expected alongside this Jenkinsfile in the
//     workspace: properties.json, iris_pipeline.yaml,
//     download_model_to_pvc_pipeline.yaml, pvc-onnx-model.yaml,
//     kserve-inferenceservice.yaml. No other script/file is required.
//   * PHASE_LIB below (a plain Groovy string, never written to disk) holds
//     the SAME bash functions as pipeline.groovy - jq_get/jq_set,
//     _sanitize_json, api_get/api_post, upload_pipeline, poll_run,
//     phase_train (phases 1-3), phase_record_version (phase 4),
//     res_exists/free_name/names_key/resolve_names/require_names/state_get,
//     render_isvc_manifest, phase_pvc (phase 5), phase_stage_model (phase 6),
//     phase_deploy (phase 7), phase_infer (phase 8), phase_preflight
//     (phase 0) - each Jenkins stage sources this same library text and
//     calls exactly one of those functions, matching pipeline.groovy's own
//     structure 1:1 (its "main" loop just dispatches to these same
//     functions by phase number).
//   * The ONE deliberate difference from pipeline.groovy: the Jenkins agent
//     has oc/jq/curl but NOT python3/python, so _sanitize_json - needed to
//     work around a KFP ml-pipeline API bug where some responses (e.g.
//     /pipelines/{id}/versions) embed component shell commands with raw,
//     unescaped control characters inside JSON string values (invalid per
//     RFC 8259; jq rejects it) - is implemented with sed/tr instead of
//     python3. Behavior is identical: embedded CR/LF/TAB are escaped to
//     \r/\n/\t, any other stray control byte is dropped.
//   * All "echo "$var" | jq ..." is deliberately "printf '%s\n' "$var" | jq
//     ..." instead: POSIX sh's builtin echo reinterprets backslash escapes
//     (turning a literal "\n" produced by the sanitizer back into a real
//     newline byte), undoing it; bash's echo does not, so this depends on
//     which shell a step actually runs under. printf has no such ambiguity.
//   * Pipelines are always pushed as a NEW version via upload_version when a
//     pipeline with the same display_name already exists - KFP never
//     re-reads an uploaded pipeline from disk, so without this every run
//     would keep silently executing whatever was first ever uploaded under
//     that name.
//   * Pipeline version lists are NOT guaranteed newest-first - select by
//     sort_by(.created_at) | last, never index [0].
//   * No tracking_uri parameter is passed to any KFP pipeline: the DSPA's
//     direct MLflow integration injects KFP_MLFLOW_CONFIG into every task
//     pod automatically; components read the endpoint from there.
//   * Phase 7 patches the shared KServe config (inferenceservice-config in
//     redhat-ods-applications) - requires that right on the agent/SA.
//   * .deploy_state.json and .last_training_run_id are runtime state this
//     workflow itself produces in the workspace to carry data between
//     stages (separate "sh" processes) - exactly as pipeline.groovy already
//     does between phases; they are not external dependencies.
//   * Stages are strictly sequential: each depends on the previous phase.
// =============================================================================

disableConcurrentBuilds()

// ---------------------------------------------------------------------------
// Shared phase-function library (same functions/logic as pipeline.groovy).
// A plain Groovy string - never written to the workspace as a file. Each
// stage's "sh" step is this text plus exactly one "phase_X" call appended.
// ---------------------------------------------------------------------------
def PHASE_LIB = '''#!/usr/bin/env bash
set -euo pipefail

export NS="${NS:-$(jq -r '.namespace // empty' "$PROPS")}"
export NS="${NS:-proj-onnx-model}"
export TOKEN="${TOKEN:-$(oc whoami -t)}"
export KFP_HOST="https://$(oc get route ds-pipeline-dspa -n $NS -o jsonpath='{.spec.host}')"
export API="$KFP_HOST/apis/v2beta1"
# MLflow has no external Route in RHOAI - only an in-cluster ClusterIP Service
# (redhat-ods-applications/mlflow). KFP's own direct integration reaches it the
# same way (KFP_MLFLOW_CONFIG.endpoint is this exact in-cluster URL) - derive
# it live from the Service, never as a properties.json/customer input.
MLFLOW_SVC_PORT=$(oc get svc mlflow -n redhat-ods-applications -o jsonpath='{.spec.ports[0].port}')
export MLFLOW_URI="https://mlflow.redhat-ods-applications.svc:${MLFLOW_SVC_PORT}/mlflow"
export DEPLOY_ENVIRONMENT="${DEPLOY_ENVIRONMENT:-sit}"

jq_get() { jq -r "$1" "$PROPS"; }
jq_set() { jq "$@" "$PROPS" > "$PROPS.tmp" && mv "$PROPS.tmp" "$PROPS"; }

# No python3 on this Jenkins agent - sed/tr replacement for pipeline.groovy's
# python3 sanitizer. The ml-pipeline API embeds raw, unescaped control
# characters inside some JSON string values (e.g. /pipelines/{id}/versions
# echoes component shell commands) - invalid per RFC 8259, jq rejects it.
_sanitize_json() {
  local data
  data=$(cat)
  printf '%s' "$data" \\
    | tr -d '\\000-\\010\\013\\014\\016-\\037' \\
    | sed -e ':a' -e 'N' -e '$!ba' -e 's/\\r/\\\\r/g' -e 's/\\n/\\\\n/g' -e 's/\\t/\\\\t/g'
}

api_get()  { curl -sk -H "Authorization: Bearer $TOKEN" "$API$1" | _sanitize_json; }
api_post() { curl -sk -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" "$API$1" -d "$2" | _sanitize_json; }

upload_pipeline() {
  local name="$1" yaml="$2" existing
  existing=$(api_get "/pipelines" 2>/dev/null | jq -r --arg n "$name" \\
      '.pipelines[]? | select(.display_name==$n) | .pipeline_id' | head -1 || true)
  if [[ -n "${existing:-}" ]]; then
    curl -sk -X POST -H "Authorization: Bearer $TOKEN" \\
      -F "uploadfile=@${yaml};type=application/x-yaml" \\
      "$API/pipelines/upload_version?pipelineid=${existing}&name=${name}-$(date +%s)" \\
      | _sanitize_json >/dev/null
    echo "$existing"
    return
  fi
  curl -sk -X POST -H "Authorization: Bearer $TOKEN" \\
    -F "uploadfile=@${yaml};type=application/x-yaml" \\
    "$API/pipelines/upload?name=${name}&namespace=${NS}" | _sanitize_json | jq -r '.pipeline_id'
}

poll_run() {
  local run_id="$1" state tasks
  echo "--- polling run $run_id"
  while :; do
    local json
    json=$(api_get "/runs/$run_id")
    state=$(printf '%s\\n' "$json" | jq -r '.state')
    tasks=$(printf '%s\\n' "$json" | jq -r '.run_details.task_details[]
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
  pid=$(upload_pipeline "iris-model-training" "$ROOT/iris_pipeline.yaml")
  echo "pipeline_id: $pid"

  local versions
  versions=$(api_get "/pipelines/$pid/versions")
  local pver
  pver=$(printf '%s\\n' "$versions" | jq -r '.pipeline_versions | sort_by(.created_at) | last | .pipeline_version_id')

  local params
  params=$(jq -c --arg e "${DEPLOY_ENVIRONMENT:-sit}" \\
      '.training + {s3_bucket: .[$e].s3_bucket, s3_prefix: .[$e].s3_prefix}' "$PROPS")

  local run
  run=$(api_post "/runs" "$(jq -n \\
      --arg name "iris-training-$(date +%s)" \\
      --arg pid "$pid" --arg pver "$pver" \\
      --argjson params "$params" \\
      '{display_name: $name,
        pipeline_version_reference: {pipeline_id: $pid, pipeline_version_id: $pver},
        runtime_config: {parameters: $params}}')")
  rid=$(printf '%s\\n' "$run" | jq -r '.run_id')
  echo "training run: $rid"

  poll_run "$rid"
  echo "$rid" > "$ROOT/.last_training_run_id"
}

phase_record_version() {
  echo "=== PHASE 4: record the registered model version in properties.json ==="
  local model_name run_id version
  model_name=$(jq_get '.modelName')
  run_id=$(cat "$ROOT/.last_training_run_id")

  local started_ms
  started_ms=$(api_get "/runs/$run_id" | jq -r '
      (.created_at // empty) | sub("\\\\.[0-9]+"; "") | fromdateiso8601 * 1000')
  if [[ -z "$started_ms" ]]; then
    echo "ERROR: could not read start time of KFP run $run_id"; return 1
  fi
  version=$(curl -sk -G -H "Authorization: Bearer $TOKEN" \\
      -H "X-MLFLOW-WORKSPACE: $NS" \\
      --data-urlencode "filter=name='${model_name}'" --data-urlencode "max_results=200" \\
      "$MLFLOW_URI/api/2.0/mlflow/model-versions/search" \\
    | _sanitize_json | jq -r --argjson t "$started_ms" '
        [.model_versions[]? | select((.creation_timestamp|tonumber) >= $t)
         | .version | tonumber] | max // empty')
  if [[ -z "$version" ]]; then
    echo "ERROR: no version of '$model_name' registered since run $run_id started"; return 1
  fi
  echo "registered version for run $run_id: $version"

  jq_set --arg v "$version" '.deployment.model_version = $v'
  jq_set --arg n "$model_name" '.deployment.registered_model_name = $n'
  echo "properties.json updated: .deployment.model_version=$version"
}

STATE="$ROOT/.deploy_state.json"

res_exists() {
  local out
  if out=$(oc get "$1" "$2" -n "$NS" -o name 2>&1); then return 0; fi
  if grep -qiE 'NotFound|not found' <<<"$out"; then return 1; fi
  echo "ERROR: cannot check $1/$2 in $NS: $out" >&2
  exit 2
}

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
  if [[ -f "$STATE" && "$(jq -r '.key // empty' "$STATE")" == "$(names_key)" ]]; then return 0; fi
  isvc=$(free_name inferenceservices.serving.kserve.io "$ib" "$v") || return 1
  pvc=$(free_name pvc "$pb" "$v") || return 1
  jq -n --arg key "$(names_key)" --arg v "$v" --arg isvc "$isvc" --arg pvc "$pvc" \\
      '{key:$key, model_version:$v, isvc:$isvc, pvc:$pvc}' > "$STATE"
}

require_names() {
  if [[ ! -f "$STATE" || "$(jq -r '.key // empty' "$STATE")" != "$(names_key)" ]]; then
    echo "ERROR: deployment names not resolved for this model version - run phase 5 first" >&2; return 1
  fi
}
state_get() { jq -r ".$1" "$STATE"; }

render_isvc_manifest() {
  oc create --dry-run=client -f "$ROOT/kserve-inferenceservice.yaml" -o json 2>/dev/null \\
    | jq -cs --arg ns "$NS" --arg isvc "$1" --arg pvc "$2" --arg dir "$3" '
        [ .[] | (if .kind=="List" then .items[] else . end)
          | .metadata.namespace = $ns
          | if .kind=="InferenceService" then
              .metadata.name = $isvc
              | .metadata.annotations["openshift.io/display-name"] = $isvc
              | .spec.predictor.model.storageUri = "pvc://\\($pvc)/\\($dir)"
            else . end ]
        | {apiVersion:"v1", kind:"List", items: .}'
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
  sed -e "s|namespace: proj-onnx-model.*|namespace: $NS|" \\
      -e "s|^  name: onnx-model-storage.*|  name: $pvc|" \\
      -e "s|storage: 2Gi.*|storage: $size|" \\
      -e "s|storageClassName: gp3-csi.*|storageClassName: $sc|" \\
      "$ROOT/pvc-onnx-model.yaml" | oc apply -n "$NS" -f - >/dev/null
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
  pid=$(upload_pipeline "mlflow-to-pvc-downloader" "$ROOT/download_model_to_pvc_pipeline.yaml")
  pver=$(api_get "/pipelines/$pid/versions" | jq -r '.pipeline_versions | sort_by(.created_at) | last | .pipeline_version_id')

  params=$(jq -c \\
      '{registered_model_name: .deployment.registered_model_name,
        model_version: .deployment.model_version,
        onnx_artifact_subpath: .deployment.onnx_artifact_subpath,
        model_name: .deployment.model_name,
        version_dir: .deployment.version_dir,
        pvc_name: $pvc,
        pip_index_url: (.deployment.pip_index_url // ""),
        pip_trusted_host: (.deployment.pip_trusted_host // "")}' \\
      --arg pvc "$pvc" "$PROPS")

  run=$(api_post "/runs" "$(jq -n \\
      --arg name "mlflow-to-pvc-$(date +%s)" \\
      --arg pid "$pid" --arg pver "$pver" \\
      --argjson params "$params" \\
      '{display_name: $name,
        pipeline_version_reference: {pipeline_id: $pid, pipeline_version_id: $pver},
        runtime_config: {parameters: $params}}')")
  rid=$(printf '%s\\n' "$run" | jq -r '.run_id')
  echo "staging run: $rid"
  poll_run "$rid"
}

phase_deploy() {
  echo "=== PHASE 7: apply KServe ServingRuntime + InferenceService ==="
  require_names || return 1
  local isvc pvc dir rendered patch
  isvc=$(state_get isvc); pvc=$(state_get pvc); dir=$(jq_get '.deployment.model_name')
  echo "InferenceService '$isvc'  <-  pvc://$pvc/$dir"

  rendered=$(render_isvc_manifest "$isvc" "$pvc" "$dir")
  if [[ "$(printf '%s\\n' "$rendered" | jq -r '[.items[].kind] | sort | join(",")' 2>/dev/null)" != "InferenceService,ServingRuntime" ]]; then
    echo "ERROR: could not render ServingRuntime + InferenceService from $ROOT/kserve-inferenceservice.yaml"; return 1
  fi

  patch=$(oc get cm inferenceservice-config -n redhat-ods-applications \\
      -o jsonpath='{.data.storageInitializer}' \\
    | jq -c '{data: {storageInitializer: (. + {enablePVC: true} | tojson)}}')
  oc patch cm inferenceservice-config -n redhat-ods-applications --type=merge -p "$patch" >/dev/null
  printf '%s\\n' "$rendered" | oc apply -f - >/dev/null

  echo "waiting for InferenceService $isvc to be Ready (status, not just condition name)..."
  if ! oc wait --for=condition=Ready "inferenceservice/$isvc" -n "$NS" --timeout=300s; then
    echo "--- InferenceService did not become Ready; diagnostics:"
    oc get inferenceservice "$isvc" -n "$NS" \\
       -o jsonpath='{range .status.conditions[*]}{.type}={.status} {.reason} {.message}{"\\n"}{end}' || true
    oc get pods -n "$NS" 2>/dev/null | grep -E "NAME|$isvc" || true
    return 1
  fi
  echo "InferenceService $isvc Ready"
}

phase_infer() {
  echo "=== PHASE 8: inference smoke test (oc port-forward) ==="
  require_names || return 1
  local isvc port="${SMOKE_PORT:-18888}" cport pf out="" i
  isvc=$(state_get isvc)
  cport=$(oc get deploy "$isvc-predictor" -n "$NS" \\
      -o jsonpath='{.spec.template.spec.containers[?(@.name=="kserve-container")].ports[0].containerPort}' 2>/dev/null || true)
  if [[ -z "$cport" ]]; then echo "ERROR: Deployment $isvc-predictor (container kserve-container) not found in $NS"; return 1; fi
  oc port-forward -n "$NS" "deploy/$isvc-predictor" "$port:$cport" >/dev/null 2>&1 &
  pf=$!
  for i in $(seq 1 30); do
    if ! kill -0 "$pf" 2>/dev/null; then echo "ERROR: oc port-forward exited (is local port $port busy?)"; break; fi
    out=$(curl -s -m 5 -X POST "http://127.0.0.1:$port/v2/models/$isvc/infer" \\
      -H "Content-Type: application/json" \\
      -d '{"inputs":[{"name":"float_input","shape":[3,4],"datatype":"FP32","data":[5.1,3.5,1.4,0.2,6.7,3.0,5.2,2.3,5.9,3.0,4.2,1.5]}]}' || true)
    printf '%s\\n' "$out" | jq -e '.outputs' >/dev/null 2>&1 && break
    sleep 3
  done
  kill "$pf" 2>/dev/null || true; wait "$pf" 2>/dev/null || true
  echo "--- inference response:"; echo "$out"
  if printf '%s\\n' "$out" | jq -e '.outputs[] | select(.name=="label") | .data == [0, 2, 1]' >/dev/null 2>&1; then
    echo "--- smoke test PASSED"
  else
    echo "--- smoke test FAILED (unexpected or missing output)"; return 1
  fi
}

phase_preflight() {
  echo "=== PHASE 0: preflight checks ==="
  local fail=0
  ok()  { echo "  [ok]   $*"; }
  bad() { echo "  [FAIL] $*"; fail=1; }

  local k
  for k in modelName namespace training.registered_model_name deployment.registered_model_name \\
           deployment.model_name deployment.isvc_name deployment.pvc_name deployment.pvc_size \\
           deployment.storage_class deployment.onnx_artifact_subpath deployment.version_dir \\
           "${DEPLOY_ENVIRONMENT:-sit}.s3_bucket" "${DEPLOY_ENVIRONMENT:-sit}.s3_prefix"; do
    if [[ -n "$(jq -r ".$k // empty" "$PROPS")" ]]; then :; else bad "properties.json: '$k' is missing/empty"; fi
  done

  local mn tn dn
  mn=$(jq_get '.modelName'); tn=$(jq_get '.training.registered_model_name'); dn=$(jq_get '.deployment.registered_model_name // ""')
  if [[ "$mn" == "$tn" ]]; then ok "modelName == training.registered_model_name ($mn)"
  else bad "modelName ($mn) != training.registered_model_name ($tn): phase 4 would look up the wrong model"; fi
  [[ -z "$dn" || "$dn" == "$mn" ]] || bad "deployment.registered_model_name ($dn) != modelName ($mn)"

  local nm
  for nm in isvc_name pvc_name; do
    local val; val=$(jq_get ".deployment.$nm")
    if [[ "$val" =~ ^[a-z0-9]([-a-z0-9]*[a-z0-9])?$ && ${#val} -le 40 ]]; then ok "deployment.$nm '$val' is a valid name"
    else bad "deployment.$nm '$val' must be lowercase alphanumerics/'-' (DNS-1123) and <= 40 chars (room for '-<version>' and '-predictor')"; fi
  done
  local md; md=$(jq_get '.deployment.model_name')
  [[ "$md" =~ ^[A-Za-z0-9._-]+$ ]] && ok "deployment.model_name '$md' = folder on the PVC (OVMS serves the model under the ISVC name)" \\
    || bad "deployment.model_name '$md' must be a plain folder name"

  local b
  for nm in "inferenceservices.serving.kserve.io:isvc_name" "pvc:pvc_name"; do
    b=$(jq_get ".deployment.${nm#*:}")
    if res_exists "${nm%%:*}" "$b"; then ok "'$b' already exists -> will be deployed as '$b-<model version>'"
    else ok "'$b' is free -> will be used as is"; fi
  done

  local mf="$ROOT/kserve-inferenceservice.yaml" rendered rt
  if [[ ! -f "$mf" ]]; then bad "missing $mf"
  else
    rendered=$(render_isvc_manifest "preflight-isvc" "preflight-pvc" "$md" 2>/dev/null || true)
    if [[ "$(printf '%s\\n' "$rendered" | jq -r '[.items[].kind] | sort | join(",")' 2>/dev/null)" == "InferenceService,ServingRuntime" ]]; then
      ok "manifest renders (ServingRuntime + InferenceService; name, namespace, storageUri injected)"
      rt=$(printf '%s\\n' "$rendered" | jq -r '.items[] | select(.kind=="InferenceService") | .spec.predictor.model.runtime')
      printf '%s\\n' "$rendered" | jq -e --arg rt "$rt" '.items[] | select(.kind=="ServingRuntime" and .metadata.name==$rt)' >/dev/null 2>&1 \\
        && ok "InferenceService runtime '$rt' is defined in the manifest" || bad "InferenceService runtime '$rt' is not defined in the manifest"
    else bad "could not render ServingRuntime + InferenceService from $mf"; fi
  fi

  local f
  for f in "$ROOT/iris_pipeline.yaml" "$ROOT/download_model_to_pvc_pipeline.yaml" "$ROOT/pvc-onnx-model.yaml"; do
    [[ -f "$f" ]] && ok "found ${f#$ROOT/}" || bad "missing ${f#$ROOT/}"
  done

  oc whoami >/dev/null 2>&1 && ok "oc logged in as $(oc whoami)" || bad "oc is not logged in"
  oc get ns "$NS" >/dev/null 2>&1 && ok "namespace $NS exists" || bad "namespace $NS not found"
  local code
  code=$(curl -sk -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOKEN" "$API/pipelines?page_size=1" || true)
  [[ "$code" == "200" ]] && ok "KFP API reachable ($KFP_HOST)" || bad "KFP API returned HTTP $code ($KFP_HOST)"
  code=$(curl -sk -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $TOKEN" -H "X-MLFLOW-WORKSPACE: $NS" \\
        "$MLFLOW_URI/api/2.0/mlflow/experiments/search?max_results=1" || true)
  [[ "$code" == "200" ]] && ok "MLflow reachable ($MLFLOW_URI)" || bad "MLflow returned HTTP $code ($MLFLOW_URI)"

  local sa="system:serviceaccount:$NS:pipeline-runner-dspa" res allowed
  if oc get sa pipeline-runner-dspa -n "$NS" >/dev/null 2>&1; then
    ok "ServiceAccount pipeline-runner-dspa exists"
    for res in experiments registeredmodels; do
      allowed=$(printf '{"apiVersion":"authorization.k8s.io/v1","kind":"SubjectAccessReview","spec":{"user":"%s","resourceAttributes":{"group":"mlflow.kubeflow.org","resource":"%s","verb":"create","namespace":"%s"}}}' \\
          "$sa" "$res" "$NS" | oc create -f - -o jsonpath='{.status.allowed}' 2>/dev/null || true)
      [[ "$allowed" == "true" ]] && ok "pipeline-runner-dspa may create MLflow $res" \\
        || bad "pipeline-runner-dspa may NOT create MLflow $res (bind ClusterRole mlflow-operator-mlflow-integration to it in $NS)"
    done
  else bad "ServiceAccount pipeline-runner-dspa not found in $NS"; fi

  local sc; sc=$(jq_get '.deployment.storage_class')
  oc get storageclass "$sc" >/dev/null 2>&1 && ok "storage class $sc exists" || bad "storage class $sc not found"
  oc auth can-i patch configmap/inferenceservice-config -n redhat-ods-applications >/dev/null 2>&1 \\
    && ok "may patch inferenceservice-config (phase 7)" || bad "may NOT patch configmap inferenceservice-config in redhat-ods-applications (phase 7 needs it)"

  if [[ $fail -ne 0 ]]; then echo "=== PREFLIGHT FAILED - fix the [FAIL] items above before running ==="; return 1; fi
  echo "=== preflight passed ==="
}
'''

pipeline {
    agent any

    options {
        timestamps()
        timeout(time: 90, unit: 'MINUTES')
    }

    environment {
        ROOT  = "${env.WORKSPACE}"
        PROPS = "${env.WORKSPACE}/properties.json"
    }

    stages {
        stage('Phase 0: Preflight') {
            steps { sh PHASE_LIB + '\nphase_preflight\n' }
        }

        stage('Phase 1-3: Train') {
            steps {
                timeout(time: 40, unit: 'MINUTES') {
                    sh PHASE_LIB + '\nphase_train\n'
                }
            }
        }

        stage('Phase 4: Record Registered Model Version') {
            steps { sh PHASE_LIB + '\nphase_record_version\n' }
        }

        stage('Phase 5: Create PVC') {
            steps {
                timeout(time: 5, unit: 'MINUTES') {
                    sh PHASE_LIB + '\nphase_pvc\n'
                }
            }
        }

        stage('Phase 6: Stage Model to PVC') {
            steps {
                timeout(time: 20, unit: 'MINUTES') {
                    sh PHASE_LIB + '\nphase_stage_model\n'
                }
            }
        }

        stage('Phase 7: Deploy KServe InferenceService') {
            steps {
                timeout(time: 15, unit: 'MINUTES') {
                    sh PHASE_LIB + '\nphase_deploy\n'
                }
            }
        }

        stage('Phase 8: Inference Smoke Test') {
            steps {
                timeout(time: 10, unit: 'MINUTES') {
                    sh PHASE_LIB + '\nphase_infer\n'
                }
            }
        }
    }

    post {
        always {
            archiveArtifacts artifacts: 'properties.json,.last_training_run_id,.deploy_state.json',
                             allowEmptyArchive: true
        }
        success {
            echo 'Iris MLOps workflow COMPLETE: trained, evaluated, registered (MLflow), staged on PVC, deployed on KServe, smoke test PASSED.'
        }
        failure {
            echo 'Iris MLOps workflow FAILED - see the failing stage log above.'
        }
    }
}
