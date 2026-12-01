"""KFP component for ONNX conversion + OpenVINO validation (self-contained)."""

from typing import NamedTuple

from kfp import dsl


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def convert_and_validate_onnx(
    model: dsl.Input[dsl.Model],
    test_dataset: dsl.Input[dsl.Dataset],
    onnx_model: dsl.Output[dsl.Model],
    onnx_metadata: dsl.Output[dsl.Artifact],
    openvino_validation_report: dsl.Output[dsl.Artifact],
    prediction_comparison_report: dsl.Output[dsl.Artifact],
    mlflow_run_id: str = "",
    agreement_threshold: float = 0.95,
    pip_index_url: str = "",
    pip_trusted_host: str = "",
) -> NamedTuple("Outputs", [("ov_validation_status", str), ("agreement_pct", float)]):
    """skl2onnx conversion -> structure check -> OpenVINO convert/compile/infer.

    The DS runtime image lacks the ONNX toolchain; it is installed at task
    runtime with exact pins (pip_index_url/pip_trusted_host support customer
    mirrors). OpenVINO cannot convert TreeEnsembleClassifier, so the graph is
    rewritten to primitive ops and gated on scikit-learn agreement.
    """
    import importlib
    import json
    import os
    import shutil
    import subprocess
    import sys

    for _mod, _pkg in [
        ("skl2onnx", "skl2onnx==1.20.0"),
        ("onnx", "onnx==1.22.0"),
        ("onnxruntime", "onnxruntime==1.25.0"),
        ("openvino", "openvino==2026.2.1"),
    ]:
        try:
            importlib.import_module(_mod)
        except ImportError:
            pip_args = [sys.executable, "-m", "pip", "install", "--quiet"]
            if pip_index_url:
                pip_args += ["--index-url", pip_index_url]
            for _h in [h for h in pip_trusted_host.split(",") if h.strip()]:
                pip_args += ["--trusted-host", _h.strip()]
            print("installing", _pkg)
            subprocess.check_call(pip_args + [_pkg])

    import joblib
    import numpy as np
    import onnx
    import onnxruntime as ort
    import pandas as pd
    import skl2onnx
    from onnx import TensorProto, helper
    from skl2onnx.common.data_types import FloatTensorType

    def _write_json(path, payload):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as h:
            json.dump(payload, h, indent=2, sort_keys=True, default=str)
        os.replace(tmp, path)

    # ---- 1. skl2onnx conversion (zipmap OFF: OpenVINO cannot convert it) ---
    with open(model.path, "rb") as h:
        bundle = joblib.load(h)
    clf = bundle["model"]
    feature_names = bundle.get("feature_names") or [
        "sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    n_features = len(feature_names)

    df = pd.read_csv(test_dataset.path)
    X_test = df[feature_names].to_numpy(dtype=np.float32)
    skl_predictions = np.asarray(clf.predict(X_test)).astype(np.int64)

    onx = skl2onnx.convert_sklearn(
        clf,
        initial_types=[("float_input", FloatTensorType([None, n_features]))],
        options={id(clf): {"zipmap": False}},
        target_opset={"": 15, "ai.onnx.ml": 1},
    )
    os.makedirs(onnx_model.path, exist_ok=True)
    onnx_path = os.path.join(onnx_model.path, "model.onnx")
    with open(onnx_path, "wb") as h:
        h.write(onx.SerializeToString())
    print("converted to ONNX:", onnx_path, os.path.getsize(onnx_path), "bytes")

    # ---- 2. structure validation -------------------------------------------
    model_check = onnx.load(onnx_path)
    onnx.checker.check_model(model_check, full_check=True)
    structure = {
        "opsets": [{"domain": o.domain or "ai.onnx", "version": o.version}
                   for o in model_check.opset_import],
        "operator_types": sorted({n.op_type for n in model_check.graph.node}),
        "inputs": [{"name": i.name,
                    "dtype": onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type)}
                   for i in model_check.graph.input],
    }
    _write_json(onnx_metadata.path, {
        "producer": "skl2onnx", "skl2onnx_version": skl2onnx.__version__,
        "n_features": n_features, "feature_names": feature_names,
        "structure": structure,
    })

    # ---- 3. rewrite to primitive ops (OpenVINO has no TreeEnsemble rule) ---
    tec = next(n for n in model_check.graph.node if n.op_type == "TreeEnsembleClassifier")

    def _attr_list(node, name):
        for a in node.attribute:
            if a.name == name:
                if a.type == onnx.AttributeProto.FLOATS: return list(a.floats)
                if a.type == onnx.AttributeProto.INTS: return list(a.ints)
                if a.type == onnx.AttributeProto.STRINGS: return [s.decode() for s in a.strings]
                if a.type == onnx.AttributeProto.STRING: return [a.s.decode()]
        raise ValueError(f"attribute {name!r} missing")

    tree_ids = _attr_list(tec, "nodes_treeids")
    feat = _attr_list(tec, "nodes_featureids")
    thr = _attr_list(tec, "nodes_values")
    modes = _attr_list(tec, "nodes_modes")
    true_ids = _attr_list(tec, "nodes_truenodeids")
    false_ids = _attr_list(tec, "nodes_falsenodeids")
    c_tree = _attr_list(tec, "class_treeids")
    c_node = _attr_list(tec, "class_nodeids")
    c_class = _attr_list(tec, "class_ids")
    c_weight = _attr_list(tec, "class_weights")
    post = (_attr_list(tec, "post_transform") or ["NONE"])[0]

    n_nodes = len(modes)
    n_classes = max(c_class) + 1
    trees = sorted(set(tree_ids))
    n_leaves = sum(1 for m in modes if m == "LEAF")
    node_ord = {}; counters = {}
    for i, t in enumerate(tree_ids):
        node_ord[(t, counters.get(t, 0))] = i
        counters[t] = counters.get(t, 0) + 1
    global_leaf = {}
    for i, m in enumerate(modes):
        if m == "LEAF":
            global_leaf[i] = len(global_leaf)

    def add_init(name, arr):
        arr = np.asarray(arr)
        dt = TensorProto.FLOAT if arr.dtype == np.float32 else (
            TensorProto.DOUBLE if arr.dtype == np.float64 else TensorProto.INT64)
        new_inits.append(helper.make_tensor(name, dt, list(arr.shape), arr.flatten().tolist()))

    new_inits, new_nodes = [], []

    def n(op, ins, outs, **attrs):
        new_nodes.append(helper.make_node(op, ins, outs, **attrs))

    def axes_init(name, axes):
        add_init(name, np.asarray(axes, dtype=np.int64))
        return name

    # EXACT comparisons: LEQ -> LessOrEqual, LT -> Less, in float64 (skl2onnx
    # stores thresholds as doubles; float32 rounding flips boundary samples).
    add_init("cfe_feat_idx", np.asarray(feat, dtype=np.int64))
    t_arr = np.asarray(thr, dtype=np.float64)
    modes_arr = np.asarray(modes)
    add_init("cfe_rhs_leq", np.where(modes_arr == "BRANCH_LEQ", t_arr, 0.0).reshape(1, n_nodes))
    add_init("cfe_rhs_lt", np.where(modes_arr == "BRANCH_LT", t_arr, 0.0).reshape(1, n_nodes))
    add_init("cfe_is_leq", (modes_arr == "BRANCH_LEQ").astype(np.float64).reshape(1, n_nodes))
    add_init("cfe_is_lt", (modes_arr == "BRANCH_LT").astype(np.float64).reshape(1, n_nodes))
    n("Gather", [tec.input[0], "cfe_feat_idx"], ["cfe_gathered"], axis=1)
    n("Cast", ["cfe_gathered"], ["cfe_x64"], to=TensorProto.DOUBLE)
    n("LessOrEqual", ["cfe_x64", "cfe_rhs_leq"], ["cfe_leq_b"])
    n("Less", ["cfe_x64", "cfe_rhs_lt"], ["cfe_lt_b"])
    n("Cast", ["cfe_leq_b"], ["cfe_leq_f"], to=TensorProto.DOUBLE)
    n("Cast", ["cfe_lt_b"], ["cfe_lt_f"], to=TensorProto.DOUBLE)
    n("Mul", ["cfe_leq_f", "cfe_is_leq"], ["cfe_leq_m"])
    n("Mul", ["cfe_lt_f", "cfe_is_lt"], ["cfe_lt_m"])
    n("Add", ["cfe_leq_m", "cfe_lt_m"], ["cfe_bit"])
    add_init("cfe_one", np.array([1.0], dtype=np.float64))
    n("Sub", ["cfe_one", "cfe_bit"], ["cfe_bit_inv"])

    # path indicators: AND over edges == ReduceMin; off-path excluded via 1e9
    BIG = 1e9
    t_hit = np.zeros((n_nodes, n_leaves), dtype=np.float64)
    f_hit = np.zeros((n_nodes, n_leaves), dtype=np.float64)
    off = np.ones((n_nodes, n_leaves), dtype=np.float64)
    for t in trees:
        stack = [(0, ())]
        while stack:
            nid, path = stack.pop()
            gi = node_ord[(t, nid)]
            if modes[gi] == "LEAF":
                col = global_leaf[gi]
                for (e, took) in path:
                    (t_hit if took else f_hit)[e, col] = 1.0
                    off[e, col] = 0.0
            else:
                stack.append((true_ids[gi], path + ((gi, True),)))
                stack.append((false_ids[gi], path + ((gi, False),)))
    add_init("cfe_t_hit", t_hit.reshape(1, n_nodes, n_leaves))
    add_init("cfe_f_hit", f_hit.reshape(1, n_nodes, n_leaves))
    add_init("cfe_off", (off * BIG).reshape(1, n_nodes, n_leaves))
    ax2 = axes_init("cfe_ax2", [2])
    n("Unsqueeze", ["cfe_bit", ax2], ["cfe_bit3"])
    n("Unsqueeze", ["cfe_bit_inv", ax2], ["cfe_bit_inv3"])
    n("Mul", ["cfe_bit3", "cfe_t_hit"], ["cfe_mt3"])
    n("Mul", ["cfe_bit_inv3", "cfe_f_hit"], ["cfe_mf3"])
    n("Add", ["cfe_mt3", "cfe_mf3"], ["cfe_mtf3"])
    n("Add", ["cfe_mtf3", "cfe_off"], ["cfe_m3"])
    ax1 = axes_init("cfe_ax1", [1])
    n("ReduceMin", ["cfe_m3", ax1], ["cfe_reached"], keepdims=0)

    # leaf scores: class_weights carry the leaf value per (tree, node, class)
    lw_mat = np.zeros((n_leaves, n_classes), dtype=np.float64)
    for t, nid, c, w in zip(c_tree, c_node, c_class, c_weight):
        gi = node_ord.get((t, nid))
        if gi is not None and modes[gi] == "LEAF":
            lw_mat[global_leaf[gi], c] += np.float64(w)
    add_init("cfe_lw", lw_mat)
    n("MatMul", ["cfe_reached", "cfe_lw"], ["cfe_scores"])

    # ORT accumulates votes in float32 - cast BEFORE argmax to match semantics
    n("Cast", ["cfe_scores"], ["cfe_probs_f32"], to=TensorProto.FLOAT)
    n("ArgMax", ["cfe_probs_f32"], ["cfe_argmax"], axis=1, keepdims=1)
    add_init("cfe_shape", np.array([-1], dtype=np.int64))
    n("Reshape", ["cfe_argmax", "cfe_shape"], ["cfe_label_flat"])
    n("Cast", ["cfe_label_flat"], [tec.output[0]], to=TensorProto.INT64)
    if len(tec.output) > 1:
        n("Identity", ["cfe_probs_f32"], [tec.output[1]])

    keep = [nd for nd in model_check.graph.node if nd.op_type != "TreeEnsembleClassifier"]
    new_graph = helper.make_graph(
        nodes=new_nodes + keep, name=model_check.graph.name + "-ov",
        inputs=list(model_check.graph.input), outputs=list(model_check.graph.output),
        initializer=list(model_check.graph.initializer) + new_inits)
    default_opset = next((o.version for o in model_check.opset_import if o.domain == ""), 18)
    new_model = helper.make_model(
        new_graph, producer_name="iris-kfp/tree-to-primitive",
        opset_imports=[helper.make_opsetid("", max(18, default_opset)),
                       helper.make_opsetid("ai.onnx.ml", 1)])
    new_model.ir_version = model_check.ir_version
    onnx.checker.check_model(new_model)

    # ---- parity gate: vs scikit-learn ground truth --------------------------
    def _ort_labels(mm):
        with __import__("tempfile").NamedTemporaryFile(suffix=".onnx", delete=False) as t:
            onnx.save(mm, t.name)
            tmp = t.name
        labels = np.asarray(ort.InferenceSession(tmp).run(None, {"float_input": check_X})[0]).ravel()
        os.unlink(tmp)
        return labels

    check_X = X_test  # real test data as the parity set
    orig_vs_skl = float((_ort_labels(model_check) == skl_predictions).mean())
    new_vs_skl = float((_ort_labels(new_model) == skl_predictions).mean())
    if orig_vs_skl < 0.90:
        raise RuntimeError(
            f"skl2onnx export disagrees with scikit-learn on "
            f"{1 - orig_vs_skl:.1%} of rows - export not faithful.")
    if new_vs_skl < orig_vs_skl:
        raise RuntimeError(
            f"rewrite lost fidelity: sklearn-agreement {new_vs_skl:.4f} vs "
            f"{orig_vs_skl:.4f} for the original export.")
    print("rewrite parity: sklearn-agreement %.4f on %d rows" % (new_vs_skl, len(check_X)))

    onnx.save(new_model, os.path.join(onnx_model.path, "model-ov.onnx"))

    # ---- 4. OpenVINO Runtime validation -------------------------------------
    import openvino as ov

    def _ov_outputs_to_labels(result, n_cls):
        labels = None
        for out, value in result.items():
            arr = np.asarray(value)
            if arr.ndim == 1:
                labels = arr.astype(np.int64)
            elif arr.ndim == 2 and arr.shape[1] == 1:
                labels = arr.astype(np.int64).ravel()
            elif arr.ndim == 2 and arr.shape[1] == n_cls:
                labels = np.argmax(arr, axis=1)
        if labels is None:
            raise RuntimeError(f"cannot map OpenVINO outputs to labels")
        return labels

    core = ov.Core()
    try:
        ov_model = ov.convert_model(onnx_path)
        direct_ok = True
    except Exception as exc:
        if "TreeEnsembleClassifier" not in str(exc):
            raise
        direct_ok = False
        ov_model = ov.convert_model(os.path.join(onnx_model.path, "model-ov.onnx"))
    compiled = core.compile_model(ov_model, "CPU")
    result = compiled.create_infer_request().infer(X_test)
    ov_labels = _ov_outputs_to_labels(result, n_classes)
    agreement = float((ov_labels == skl_predictions).mean()) * 100.0
    passed = agreement >= float(agreement_threshold) * 100.0
    print("OpenVINO validation: agreement %.2f%% (threshold %.2f%%)" % (
        agreement, agreement_threshold * 100))
    if not passed:
        raise RuntimeError(
            f"OpenVINO/scikit-learn agreement {agreement:.2f}% below threshold "
            f"{agreement_threshold * 100:.2f}%.")

    ov_report = {
        "device": "CPU", "n_test_samples": int(X_test.shape[0]),
        "n_classes": n_classes, "direct_conversion_ok": direct_ok,
        "rewrite_required": not direct_ok,
        "agreement_pct": agreement, "agreement_threshold": agreement_threshold * 100.0,
        "passed": passed,
    }
    _write_json(openvino_validation_report.path, ov_report)

    comparison = {
        "n_samples": int(X_test.shape[0]),
        "skl_vs_onnxruntime_agreement_pct": float((skl_predictions == _ort_labels(model_check)).mean() * 100.0),
        "skl_vs_openvino_agreement_pct": agreement,
        "openvino_rewrite_required": not direct_ok,
    }
    _write_json(prediction_comparison_report.path, comparison)

    # ---- log to the shared MLflow run (best effort) -------------------------
    if mlflow_run_id:
        try:
            from mlflow.tracking import MlflowClient
            uri = os.environ.get("MLFLOW_TRACKING_URI", "")
            if not uri or uri.startswith(("sqlite", "file")):
                uri = "https://rh-ai.apps.ocp.jkwnt.sandbox1955.opentlc.com/mlflow"
                os.environ["MLFLOW_TRACKING_URI"] = uri
            if not os.environ.get("MLFLOW_TRACKING_AUTH"):
                os.environ["MLFLOW_TRACKING_AUTH"] = "kubernetes-namespaced"
            client = MlflowClient()
            client.log_artifact(mlflow_run_id, onnx_path, "onnx")
            if os.path.exists(os.path.join(onnx_model.path, "model-ov.onnx")):
                client.log_artifact(mlflow_run_id, os.path.join(onnx_model.path, "model-ov.onnx"), "onnx")
            client.log_artifact(mlflow_run_id, onnx_metadata.path, "onnx")
            client.log_artifact(mlflow_run_id, openvino_validation_report.path, "onnx")
            client.log_artifact(mlflow_run_id, prediction_comparison_report.path, "onnx")
            client.log_metric(mlflow_run_id, "onnx_ov_agreement_pct", agreement)
            client.set_tag(mlflow_run_id, "runtime_validation", "OpenVINO")
        except Exception as exc:
            print("WARNING: MLflow logging skipped:", exc)

    outputs = NamedTuple("Outputs", [("ov_validation_status", str), ("agreement_pct", float)])
    return outputs("PASSED", float(agreement))
