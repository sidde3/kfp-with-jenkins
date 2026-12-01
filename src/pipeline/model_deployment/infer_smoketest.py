"""Smoke-test the deployed OVMS endpoint with Iris samples from inside the cluster."""
import json
import urllib.request

URL = "http://my-onnx-model-predictor.proj-onnx-model.svc.cluster.local:8000/v2/models/my-onnx-model/infer"

# OVMS onnx runtime: input float_input [N,4]; output label [N] (int64) + probabilities [N,3]
samples = [
    [5.1, 3.5, 1.4, 0.2],  # setosa
    [6.7, 3.0, 5.2, 2.3],  # virginica
    [5.9, 3.0, 4.2, 1.5],  # versicolor
]
names = ["setosa", "versicolor", "virginica"]

payload = {
    "inputs": [{
        "name": "float_input",
        "shape": [len(samples), 4],
        "datatype": "FP32",
        "data": [v for row in samples for v in row],
    }]
}
req = urllib.request.Request(
    URL,
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    body = json.loads(resp.read())

for out in body.get("outputs", []):
    print(out["name"], out["datatype"], out["shape"], out["data"])
labels = next((o["data"] for o in body["outputs"] if o["name"] == "label"),
              body["outputs"][0]["data"])
print("predictions:", [names[int(l)] for l in labels])
