// =============================================================================
// Jenkinsfile - Iris MLOps end-to-end workflow (one Jenkins stage per phase)
//
//   Jenkins stage                         run_all.sh phase
//   -----------------------------------------------------------------
//   Login                                 (new: oc login with Jenkins credential)
//   Phase 0: Preflight Checks             ./run_all.sh 0  (validate config + cluster BEFORE training)
//   Phase 1: Upload Training Pipeline     1  (inline curl, as in phase_train)
//   Phase 2: Trigger Training Run         2  (inline curl)
//   Phase 3: Poll Training Run            3  (inline curl)
//   Phase 4: Record Model Version         ./run_all.sh 4
//   Phase 5: Create PVC                   ./run_all.sh 5
//   Phase 6: Stage Model to PVC           ./run_all.sh 6
//   Phase 7: Deploy KServe                ./run_all.sh 7
//   Phase 8: Inference Smoke Test         ./run_all.sh 8
//
// Needs Jenkins credential 'jenkins-ocp-token' (Username with password; the
// password field holds the OpenShift token). Run from SCM / BuildConfig so the
// repo files (properties.json, src/...) exist in the workspace.
// Phase 7 patches inferenceservice-config -> the token needs cluster-admin.
// =============================================================================

pipeline {
    agent any

    options {
        disableConcurrentBuilds()            // phases mutate properties.json and a RWO PVC
        timeout(time: 60, unit: 'MINUTES')   // whole workflow budget
    }

    environment {
        NS         = 'proj-onnx-model'
        // fixed, NOT parameters: the token is sent to these hosts
        OCP_SERVER = 'https://kubernetes.default.svc:443'
        MLFLOW_URI = 'https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow'
        ROOT       = "${env.WORKSPACE}"
        PROPS      = "${env.WORKSPACE}/properties.json"
        MT         = "${env.WORKSPACE}/src/pipeline/model_training"
        MD         = "${env.WORKSPACE}/src/pipeline/model_deployment"
        KUBECONFIG = "${env.WORKSPACE}/.kubeconfig"   // oc login state lives in the workspace
    }

    stages {

        stage('Login') {
            steps {
                withCredentials([usernamePassword(credentialsId: 'jenkins-ocp-token',
                                                  usernameVariable: 'OCP_USER',
                                                  passwordVariable: 'OCP_TOKEN')]) {
                    sh '''#!/usr/bin/env bash
                        set -euo pipefail
                        chmod +x "$ROOT/run_all.sh"
                        jq . "$PROPS" >/dev/null && echo "properties.json OK"
                        oc login --token="$OCP_TOKEN" --server="$OCP_SERVER" \\
                            --certificate-authority=/var/run/secrets/kubernetes.io/serviceaccount/ca.crt >/dev/null
                        echo "logged in as: $(oc whoami)"
                    '''
                }
            }
        }

        // PHASE 0 - Fail fast: validate config consistency + cluster prerequisites
        //           (names in properties.json vs manifests, MLflow/KFP access, RBAC, storage class)
        stage('Phase 0: Preflight Checks') {
            steps {
                sh '''#!/usr/bin/env bash
                    set -euo pipefail
                    "$ROOT/run_all.sh" 0
                '''
            }
        }

        // PHASE 1 - Upload (or reuse) the compiled training pipeline
        stage('Phase 1: Upload Training Pipeline') {
            steps {
                sh '''#!/usr/bin/env bash
                    set -euo pipefail
                    TOKEN=$(oc whoami -t)
                    KFP_HOST="https://$(oc get route ds-pipeline-dspa -n $NS -o jsonpath='{.spec.host}')"
                    API="$KFP_HOST/apis/v2beta1"
                    NAME="iris-model-training"
                    YAML="$MT/iris_pipeline.yaml"

                    existing=$(curl -sk -H "Authorization: Bearer $TOKEN" "$API/pipelines" \\
                        | jq -r --arg n "$NAME" \\
                          '.pipelines[]? | select(.display_name==$n) | .pipeline_id' \\
                        | head -1 || true)

                    if [[ -n "${existing:-}" ]]; then
                        echo "reusing existing pipeline: $existing"
                        echo "$existing" > "$ROOT/.pipeline_id"
                    else
                        resp=$(curl -sk -X POST \\
                            -H "Authorization: Bearer $TOKEN" \\
                            -F "uploadfile=@${YAML};type=application/x-yaml" \\
                            "$API/pipelines/upload?name=${NAME}&namespace=${NS}")
                        pid=$(echo "$resp" | jq -r '.pipeline_id')
                        if [[ -z "$pid" || "$pid" == "null" ]]; then
                            echo "ERROR: pipeline upload failed: $resp"
                            exit 1
                        fi
                        echo "$pid" > "$ROOT/.pipeline_id"
                        echo "uploaded pipeline: $pid"
                    fi
                '''
            }
        }

        // PHASE 2 - Trigger a training run (parameters from properties.json .training)
        stage('Phase 2: Trigger Training Run') {
            steps {
                sh '''#!/usr/bin/env bash
                    set -euo pipefail
                    TOKEN=$(oc whoami -t)
                    KFP_HOST="https://$(oc get route ds-pipeline-dspa -n $NS -o jsonpath='{.spec.host}')"
                    API="$KFP_HOST/apis/v2beta1"
                    pid=$(cat "$ROOT/.pipeline_id")

                    pver=$(curl -sk -H "Authorization: Bearer $TOKEN" \\
                        "$API/pipelines/$pid/versions" \\
                        | jq -r '.pipeline_versions[0].pipeline_version_id')
                    if [[ -z "$pver" || "$pver" == "null" ]]; then
                        echo "ERROR: no pipeline version found for $pid"
                        exit 1
                    fi

                    params=$(jq -c '.training' "$PROPS")

                    body=$(jq -n \\
                        --arg name "iris-training-$(date +%s)" \\
                        --arg pid "$pid" --arg pver "$pver" \\
                        --argjson params "$params" \\
                        '{display_name: $name,
                          pipeline_version_reference: {pipeline_id: $pid,
                                                       pipeline_version_id: $pver},
                          runtime_config: {parameters: $params}}')

                    resp=$(curl -sk -X POST \\
                        -H "Authorization: Bearer $TOKEN" \\
                        -H "Content-Type: application/json" \\
                        "$API/runs" -d "$body")
                    rid=$(echo "$resp" | jq -r '.run_id')
                    if [[ -z "$rid" || "$rid" == "null" ]]; then
                        echo "ERROR: run trigger failed: $resp"
                        exit 1
                    fi
                    echo "$rid" > "$ROOT/.training_run_id"
                    echo "training run: $rid"
                '''
            }
        }

        // PHASE 3 - Poll until the run SUCCEEDED
        stage('Phase 3: Poll Training Run') {
            steps {
                timeout(time: 35, unit: 'MINUTES') {
                    sh '''#!/usr/bin/env bash
                        set -euo pipefail
                        TOKEN=$(oc whoami -t)
                        KFP_HOST="https://$(oc get route ds-pipeline-dspa -n $NS -o jsonpath='{.spec.host}')"
                        API="$KFP_HOST/apis/v2beta1"
                        rid=$(cat "$ROOT/.training_run_id")

                        echo "--- polling run $rid"
                        for i in $(seq 1 60); do
                            json=$(curl -sk -H "Authorization: Bearer $TOKEN" "$API/runs/$rid")
                            state=$(echo "$json" | jq -r '.state // "UNKNOWN"')
                            echo "[$i] run state: $state"
                            echo "$json" | jq -r '(.run_details.task_details // [])[] | [.display_name, .task_id, (.state // "NO_STATE")] | @tsv' | grep -vE '^(root|iris-kfp|executor|.*-driver) ' || true

                            case "$state" in
                                SUCCEEDED)
                                    echo "--- run SUCCEEDED"
                                    echo "$rid" > "$ROOT/.last_training_run_id"   # read by phase 4
                                    exit 0 ;;
                                FAILED)
                                    echo "--- run FAILED"
                                    exit 1 ;;
                            esac
                            sleep 30
                        done
                        echo "ERROR: training run did not finish in 30 min"
                        exit 1
                    '''
                }
            }
        }

        // PHASES 4-8 use run_all.sh phase numbers (it has no name aliases)
        stage('Phase 4: Record Registered Model Version') {
            steps { sh '''#!/usr/bin/env bash
                set -euo pipefail
                "$ROOT/run_all.sh" 4
            ''' }
        }

        stage('Phase 5: Create PVC') {
            steps { sh '''#!/usr/bin/env bash
                set -euo pipefail
                "$ROOT/run_all.sh" 5
            ''' }
        }

        stage('Phase 6: Stage Model to PVC') {
            steps {
                timeout(time: 20, unit: 'MINUTES') {
                    sh '''#!/usr/bin/env bash
                        set -euo pipefail
                        "$ROOT/run_all.sh" 6
                    '''
                }
            }
        }

        stage('Phase 7: Deploy KServe InferenceService') {
            steps {
                timeout(time: 15, unit: 'MINUTES') {
                    sh '''#!/usr/bin/env bash
                        set -euo pipefail
                        "$ROOT/run_all.sh" 7
                    '''
                }
            }
        }

        stage('Phase 8: Inference Smoke Test') {
            steps {
                timeout(time: 10, unit: 'MINUTES') {
                    sh '''#!/usr/bin/env bash
                        set -euo pipefail
                        "$ROOT/run_all.sh" 8
                    '''
                }
            }
        }
    }

    post {
        always {
            archiveArtifacts artifacts: 'properties.json,.deploy_state.json,.last_training_run_id,.pipeline_id,.training_run_id',
                             allowEmptyArchive: true
            sh 'rm -f "$KUBECONFIG"'
        }
        success { echo 'Iris MLOps workflow COMPLETE: trained, registered, staged on PVC, deployed, smoke test PASSED.' }
        failure { echo 'Iris MLOps workflow FAILED - see the failing stage log above.' }
    }
}
