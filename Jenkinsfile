// End-to-end MLOps pipeline: train (KFP) -> register (MLflow) -> stage model on PVC -> deploy (KServe) -> smoke test.
// Each stage runs one phase of run_all.sh (same logic as running it by hand).
//
// Requires a Jenkins credential (Username with password (token in the password field)) with id 'jenkins-ocp-token' holding an OpenShift token
// that can use KFP (ds-pipeline-dspa route), MLflow, and edit the target namespace.
pipeline {
  agent any

  parameters {
    booleanParam(name: 'RUN_TRAINING', defaultValue: true,
                 description: 'Untick to skip training and redeploy the model_version already in properties.json')
  }

  options {
    timeout(time: 90, unit: 'MINUTES')
    disableConcurrentBuilds()          // one workflow at a time: it mutates properties.json and a RWO PVC
  }

  environment {
    NS         = 'proj-onnx-model'   // fixed, not a parameter (token is sent to this namespace's routes)
    // Fixed (not build parameters): the token is sent to these hosts, so they must not be user-controllable.
    OCP_SERVER = 'https://kubernetes.default.svc:443'
    MLFLOW_URI = 'https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow'
    KUBECONFIG = "${WORKSPACE}/.kubeconfig"   // keep oc login out of the shared Jenkins home
  }

  stages {
    stage('Checkout') {
      steps {
        checkout scm
        sh 'chmod +x run_all.sh && jq . properties.json >/dev/null && echo "properties.json OK"'
      }
    }

    stage('Login') {
      steps {
        withCredentials([usernamePassword(credentialsId: 'jenkins-ocp-token', usernameVariable: 'OCP_USER', passwordVariable: 'TOKEN')]) {
          sh '''
            oc login --token="$TOKEN" --server="${OCP_SERVER}" \
              --certificate-authority=/var/run/secrets/kubernetes.io/serviceaccount/ca.crt >/dev/null
            echo "logged in as: $(oc whoami)"
            oc get ns "$NS" -o name
          '''
        }
      }
    }

    stage('Train model (KFP)') {            // phases 1-3: upload, run, poll
      when { expression { params.RUN_TRAINING } }
      steps {
        withCredentials([usernamePassword(credentialsId: 'jenkins-ocp-token', usernameVariable: 'OCP_USER', passwordVariable: 'TOKEN')]) {
          sh './run_all.sh 1'
        }
      }
    }

    stage('Record model version') {         // phase 4: MLflow registry version -> properties.json
      when { expression { params.RUN_TRAINING } }
      steps {
        withCredentials([usernamePassword(credentialsId: 'jenkins-ocp-token', usernameVariable: 'OCP_USER', passwordVariable: 'TOKEN')]) {
          sh './run_all.sh 4'
        }
        sh 'echo "deploying model_version=$(jq -r .deployment.model_version properties.json)"'
      }
    }

    stage('Create PVC') {                   // phase 5
      steps {
        withCredentials([usernamePassword(credentialsId: 'jenkins-ocp-token', usernameVariable: 'OCP_USER', passwordVariable: 'TOKEN')]) {
          sh './run_all.sh 5'
        }
      }
    }

    stage('Stage model on PVC') {           // phase 6: download pipeline
      steps {
        withCredentials([usernamePassword(credentialsId: 'jenkins-ocp-token', usernameVariable: 'OCP_USER', passwordVariable: 'TOKEN')]) {
          sh './run_all.sh 6'
        }
      }
    }

    stage('Deploy InferenceService') {      // phase 7: KServe
      steps {
        withCredentials([usernamePassword(credentialsId: 'jenkins-ocp-token', usernameVariable: 'OCP_USER', passwordVariable: 'TOKEN')]) {
          sh './run_all.sh 7'
        }
      }
    }

    stage('Smoke test') {                   // phase 8
      steps {
        withCredentials([usernamePassword(credentialsId: 'jenkins-ocp-token', usernameVariable: 'OCP_USER', passwordVariable: 'TOKEN')]) {
          sh './run_all.sh 8'
        }
      }
    }
  }

  post {
    always {
      archiveArtifacts artifacts: 'properties.json', allowEmptyArchive: true
      sh 'rm -f "$KUBECONFIG"'
    }
    success { echo 'MLOps workflow complete' }
    failure { echo 'MLOps workflow failed - check the failing stage log' }
  }
}
