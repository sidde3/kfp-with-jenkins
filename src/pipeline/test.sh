#!/usr/bin/env bash
set -euo pipefail

export NS=proj-onnx-model
export TOKEN=$(oc whoami -t)
export KFP_HOST="https://$(oc get route ds-pipeline-dspa -n $NS -o jsonpath='{.spec.host}')"
export API="$KFP_HOST/apis/v2beta1"
export RUN_ID="7b78cdc6-b18c-4d3b-a69b-49c43ba198dc"

RUN_JSON=$(curl -sk -H "Authorization: Bearer $(oc whoami -t)" "$API/runs/$RUN_ID")
STATE=$(echo "$RUN_JSON" | jq -r '.state')

echo "Run state: $STATE"
[[ "$STATE" != "FAILED" ]] && exit 0

# Print all failed task IDs, names, and candidate node IDs
echo "--- Failed Tasks ---"
echo "$RUN_JSON" | jq -r '
  .run_details.task_details[]
  | select(.state == "FAILED")
  | "\(.task_id)\t\(.display_name)\t\([.child_tasks[]?.pod_name] | join(","))"
'

# Extract node IDs from failed executor tasks (fall back to any failed task with child_tasks)
NODE_IDS=$(echo "$RUN_JSON" | jq -r '
  [ .run_details.task_details[]
    | select(.state == "FAILED" and .display_name == "executor")
    | .child_tasks[]?.pod_name ] as $exec_nodes
  | if ($exec_nodes | length) > 0 then $exec_nodes[]
    else .run_details.task_details[] | select(.state == "FAILED") | .child_tasks[]?.pod_name
    end
')

PODS_JSON=$(oc get pod -o json)

for NODE_ID in $NODE_IDS; do
  POD_NAME=$(echo "$PODS_JSON" | jq -r --arg nid "$NODE_ID" '
    .items[]
    | select(.metadata.annotations["workflows.argoproj.io/node-id"] == $nid)
    | .metadata.name
  ')

  if [[ -n "$POD_NAME" ]]; then
    echo "--- Logs for pod: $POD_NAME (node-id: $NODE_ID) ---"
    oc logs "$POD_NAME" -c main
  fi
done
