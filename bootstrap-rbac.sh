#!/usr/bin/env bash
# =============================================================================
# bootstrap-rbac.sh - one-time cluster RBAC setup for a target namespace
#
# Grants the pipeline-runner-dspa ServiceAccount (created by the Data Science
# Pipelines Application in the target namespace) permission to create MLflow
# Model Registry entries (registeredmodels), by binding the already-existing
# mlflow-operator-mlflow-integration ClusterRole to it via a namespaced
# RoleBinding (scoped to this namespace only - NOT a ClusterRoleBinding).
#
# Without this, pipeline.groovy's preflight (phase 0) fails with:
#   [FAIL] pipeline-runner-dspa may NOT create MLflow registeredmodels
# and, if preflight were skipped, the training pipeline's register_model step
# would fail authorization once it reaches the MLflow registry.
#
# Run this ONCE per target namespace, by whoever holds RBAC-admin rights there
# (cluster-admin or namespace-admin). This is deliberately NOT part of
# pipeline.groovy / the Jenkins job: granting RBAC is a one-time cluster-setup
# action, not a per-run pipeline step.
#
# Usage:
#   ./bootstrap-rbac.sh <namespace>
#   NS=ds-sit-feast ./bootstrap-rbac.sh
# =============================================================================
set -euo pipefail

NS="${1:-${NS:-}}"
if [[ -z "$NS" ]]; then
  echo "usage: $0 <namespace>   (or: NS=<namespace> $0)" >&2
  exit 2
fi

SA="pipeline-runner-dspa"
CLUSTER_ROLE="mlflow-operator-mlflow-integration"
BINDING_NAME="pipeline-runner-dspa-mlflow-registry"

echo "=== bootstrap-rbac: namespace=$NS sa=$SA clusterrole=$CLUSTER_ROLE ==="

oc whoami >/dev/null 2>&1 || { echo "ERROR: not logged in to a cluster (oc login first)"; exit 1; }
oc get ns "$NS" >/dev/null 2>&1 || { echo "ERROR: namespace '$NS' not found"; exit 1; }
oc get sa "$SA" -n "$NS" >/dev/null 2>&1 \
  || { echo "ERROR: ServiceAccount '$SA' not found in '$NS' (is the Data Science Pipelines Application deployed there?)"; exit 1; }
oc get clusterrole "$CLUSTER_ROLE" >/dev/null 2>&1 \
  || { echo "ERROR: ClusterRole '$CLUSTER_ROLE' not found on this cluster (check the MLflow operator install)"; exit 1; }

cat <<EOF | oc apply -f -
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: $BINDING_NAME
  namespace: $NS
subjects:
- kind: ServiceAccount
  name: $SA
  namespace: $NS
roleRef:
  kind: ClusterRole
  name: $CLUSTER_ROLE
  apiGroup: rbac.authorization.k8s.io
EOF

echo "--- verifying: can $SA create MLflow registeredmodels in $NS? ---"
subj="system:serviceaccount:$NS:$SA"
allowed=$(printf '{"apiVersion":"authorization.k8s.io/v1","kind":"SubjectAccessReview","spec":{"user":"%s","resourceAttributes":{"group":"mlflow.kubeflow.org","resource":"registeredmodels","verb":"create","namespace":"%s"}}}' \
    "$subj" "$NS" | oc create -f - -o jsonpath='{.status.allowed}')
if [[ "$allowed" == "true" ]]; then
  echo "OK: $SA may now create MLflow registeredmodels in $NS"
else
  echo "FAIL: SubjectAccessReview still denies registeredmodels create - check for a conflicting deny policy"
  exit 1
fi
echo "=== done ==="
