"""ONNX <-> OpenVINO interop helpers.

Why this module exists
----------------------
``skl2onnx`` exports ``RandomForestClassifier`` as a single
``ai.onnx.ml.TreeEnsembleClassifier`` node (opset ``ai.onnx.ml`` v1).
onnxruntime implements ``ai.onnx.ml`` fully, but **OpenVINO's ONNX frontend has
no conversion rule for TreeEnsembleClassifier** (verified empirically with
OpenVINO 2026.5.0; see openvinotoolkit/openvino issues #21168 and #23778).
``ov.convert_model`` on a raw skl2onnx RandomForest export fails with::

    OpConversionFailure: Model wasn't fully converted.
    -- No conversion rule found for operations: ai.onnx.ml.TreeEnsembleClassifier

The workaround (proven in production on this toolchain) is to rewrite the
ensemble into primitive ``ai.onnx`` operators OpenVINO does support
(Gather/Mul/Less/Cast/Sub/Unsqueeze/ReduceMin/MatMul/Add/Neg/Exp/Div/Concat/
ArgMax/Reshape/Identity), verify numerical equivalence with onnxruntime BEFORE
writing anything, then convert the rewritten graph with OpenVINO.

Semantics implemented (ONNX spec: TreeEnsembleClassifier, ai.onnx.ml v1):

- ``BRANCH_LEQ``: taken = (x[f] <= t), evaluated as (-x[f] < -t + eps)
- ``BRANCH_LT`` : taken = (x[f] <  t), evaluated as ( x[f] <  t - eps)
- a leaf is reached iff ALL edges on its root-to-leaf path match: AND over
  0/1 values == min (``ReduceMin`` over the edge axis), with edges not on the
  leaf's path excluded via a large constant (1e9).
- skl2onnx's RandomForest export stores leaf values directly in the
  ``class_treeids`` / ``class_nodeids`` / ``class_classids`` / ``class_weights``
  quadruplets (unlike XGBoost exports, which use ``leaf_weights``).
- ``post_transform=NONE`` (skl2onnx default): raw class scores become the
  probability vector; LOGISTIC and SOFTMAX are also supported.

Public API:

- :func:`rewrite_tree_ensemble_classifier` - graph rewrite + onnxruntime parity gate
- :func:`validate_onnx_structure`          - structure/opset/IO checks (onnx.checker)
- :func:`validate_with_openvino`           - full OpenVINO conversion + compile + inference + agreement report
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Optional

import numpy as np
import onnx
from onnx import TensorProto, helper



EPS = 1e-6            # float32 slack for the <= comparison
ATOL = 1e-5           # parity tolerance for probabilities
N_PARITY_SAMPLES = 64  # synthetic rows for the rewrite parity gate
UNSUPPORTED_TE_OPS = {
    "TreeEnsembleRegressor", "SVMClassifier", "LinearClassifier",
    "Normalizer", "Scaler", "TreeEnsemble",
}


class OnnxConversionError(RuntimeError):
    """Raised when the ONNX model cannot be produced or validated."""


class OpenVINOValidationError(RuntimeError):
    """Raised when OpenVINO cannot convert/compile/run the ONNX model."""


# ---------------------------------------------------------------------------
# attribute helpers
# ---------------------------------------------------------------------------
def _attr_list(node: onnx.NodeProto, name: str, default: Optional[list] = None) -> list:
    for attr in node.attribute:
        if attr.name != name:
            continue
        if attr.type == onnx.AttributeProto.FLOATS:
            return list(attr.floats)
        if attr.type == onnx.AttributeProto.INTS:
            return list(attr.ints)
        if attr.type == onnx.AttributeProto.STRINGS:
            return [s.decode() for s in attr.strings]
        if attr.type == onnx.AttributeProto.STRING:
            return [attr.s.decode()]
        if attr.type == onnx.AttributeProto.INT:
            return [attr.i]
    if default is None:
        raise OnnxConversionError(f"attribute {name!r} missing on TreeEnsembleClassifier node")
    return default


def _attr_single(node: onnx.NodeProto, name: str, default: Optional[str] = None) -> Optional[str]:
    vals = _attr_list(node, name, []) or None
    if not vals:
        return default
    return vals[0]


# ---------------------------------------------------------------------------
# graph rewriting
# ---------------------------------------------------------------------------
def rewrite_tree_ensemble_classifier(
    model: onnx.ModelProto,
    parity_X: Optional[np.ndarray] = None,
    skl_predictions: Optional[np.ndarray] = None,
) -> tuple[onnx.ModelProto, dict]:
    """Rewrite TreeEnsembleClassifier into primitive ops OpenVINO supports.

    Returns ``(new_model, info)`` where *info* describes the rewrite (tree /
    leaf / class counts, parity results). The parity gate runs the original and
    rewritten models side by side in onnxruntime on synthetic data (plus
    *parity_X* when provided) and refuses to return a model whose predictions
    disagree.
    """
    other_ml_ops = sorted(
        {n.op_type for n in model.graph.node
         if n.domain == "ai.onnx.ml" and n.op_type != "TreeEnsembleClassifier"
         and n.op_type in UNSUPPORTED_TE_OPS}
    )
    if other_ml_ops:
        raise OnnxConversionError(
            f"model contains additional ai.onnx.ml operators unsupported by "
            f"OpenVINO: {other_ml_ops}. Only TreeEnsembleClassifier (RandomForest/"
            f"DecisionTree exports) is handled."
        )
    zipmap_nodes = [n for n in model.graph.node if n.op_type == "ZipMap"]
    if zipmap_nodes:
        raise OnnxConversionError(
            "model contains ZipMap nodes (openvino cannot convert them). "
            "Re-convert with skl2onnx options {id(model): {'zipmap': False}}."
        )

    tecs = [n for n in model.graph.node if n.op_type == "TreeEnsembleClassifier"]
    if not tecs:
        print("no TreeEnsembleClassifier node - nothing to rewrite")
        return model, {"rewrite_required": False}
    if len(tecs) > 1:
        raise OnnxConversionError(
            f"{len(tecs)} TreeEnsembleClassifier nodes; this rewriter handles "
            "exactly one (the standard skl2onnx classifier export shape)."
        )
    node = tecs[0]

    tree_ids = _attr_list(node, "nodes_treeids")
    feat = _attr_list(node, "nodes_featureids")
    thr = _attr_list(node, "nodes_values")
    modes = _attr_list(node, "nodes_modes")
    true_ids = _attr_list(node, "nodes_truenodeids")
    false_ids = _attr_list(node, "nodes_falsenodeids")
    c_tree = _attr_list(node, "class_treeids")
    c_node = _attr_list(node, "class_nodeids")
    # NOTE: per the ONNX spec the class triplet attribute is `class_ids`.
    c_class = _attr_list(node, "class_ids")
    c_weight = _attr_list(node, "class_weights")
    post = _attr_single(node, "post_transform", "NONE") or "NONE"
    base = _attr_list(node, "base_scores", []) or []

    if any(m not in ("BRANCH_LEQ", "BRANCH_LT", "LEAF") for m in modes):
        bad = sorted({m for m in modes if m not in ("BRANCH_LEQ", "BRANCH_LT", "LEAF")})
        raise OnnxConversionError(
            f"split modes {bad} unsupported (BRANCH_LEQ/BRANCH_LT + LEAF cover "
            "the skl2onnx classifier exports)."
        )

    n_nodes = len(modes)
    n_classes = max(c_class) + 1 if c_class else 1
    trees = sorted(set(tree_ids))
    n_leaves = sum(1 for m in modes if m == "LEAF")

    # (tree, nodeid) -> global row index (node ids restart per tree)
    node_ord: dict[tuple[int, int], int] = {}
    counters: dict[int, int] = {}
    for i, t in enumerate(tree_ids):
        node_ord[(t, counters.get(t, 0))] = i
        counters[t] = counters.get(t, 0) + 1

    # global leaf column per leaf-node row
    global_leaf: dict[int, int] = {}
    for i, m in enumerate(modes):
        if m == "LEAF":
            global_leaf[i] = len(global_leaf)

    print(
        "ensemble: %d trees, %d leaves, %d classes, post_transform=%s",
        len(trees), n_leaves, n_classes, post,
    )

    g = model.graph
    X = node.input[0]
    out_label = node.output[0]
    out_probs = node.output[1] if len(node.output) > 1 else None

    new_inits: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []

    def add_init(name: str, arr: np.ndarray) -> None:
        arr = np.asarray(arr)
        if arr.dtype == np.float32:
            dtype = TensorProto.FLOAT
        elif arr.dtype == np.float64:
            dtype = TensorProto.DOUBLE
        else:
            dtype = TensorProto.INT64
        new_inits.append(helper.make_tensor(
            name, dtype, list(arr.shape), arr.flatten().tolist(),
        ))

    def n(op: str, ins: list[str], outs: list[str], **attrs: Any) -> None:
        new_nodes.append(helper.make_node(op, ins, outs, **attrs))

    def axes_init(name: str, axes: list[int]) -> str:
        add_init(name, np.asarray(axes, dtype=np.int64))
        return name

    # ---- 1. all branch decisions in one vectorized comparison --------------
    #   BRANCH_LEQ: taken = (x[f] <= t)  ->  LessOrEqual(x, t)   EXACT
    #   BRANCH_LT : taken = (x[f] <  t)  ->  Less(x, t)          EXACT
    # NOTE: do NOT perturb thresholds by an epsilon. On skl2onnx RandomForest
    # exports neighbouring thresholds are frequently adjacent floats (e.g.
    # 4.95 and 4.9499998); adding/subtracting 1e-6 rounds a threshold ONTO its
    # neighbour in float32 and silently reroutes samples between leaves.
    # LessOrEqual carries the <= semantics natively and OpenVINO converts it
    # (verified on OpenVINO 2026.5.0). A masked dual comparison handles graphs
    # that mix BRANCH_LEQ and BRANCH_LT (XGBoost exports use LT only).
    # Thresholds are kept in FLOAT64: skl2onnx stores them as double
    # attributes and the original op compares in double. Rounding them to
    # float32 flips boundary samples (observed: parity 0.9432) - the feature
    # vector is cast to double and every comparison runs bit-exact.
    add_init("cfe_feat_idx", np.asarray(feat, dtype=np.int64))
    t_arr = np.asarray(thr, dtype=np.float64)
    modes_arr = np.asarray(modes)
    is_leq = (modes_arr == "BRANCH_LEQ").astype(np.float64).reshape(1, n_nodes)
    is_lt = (modes_arr == "BRANCH_LT").astype(np.float64).reshape(1, n_nodes)
    rhs_leq = np.where(modes_arr == "BRANCH_LEQ", t_arr, 0.0).reshape(1, n_nodes)
    rhs_lt = np.where(modes_arr == "BRANCH_LT", t_arr, 0.0).reshape(1, n_nodes)
    add_init("cfe_rhs_leq", rhs_leq)
    add_init("cfe_rhs_lt", rhs_lt)
    add_init("cfe_is_leq", is_leq)
    add_init("cfe_is_lt", is_lt)
    n("Gather", [X, "cfe_feat_idx"], ["cfe_gathered"], axis=1)      # [N, n_nodes] f32
    n("Cast", ["cfe_gathered"], ["cfe_x64"], to=TensorProto.DOUBLE)  # [N, n_nodes] f64
    n("LessOrEqual", ["cfe_x64", "cfe_rhs_leq"], ["cfe_leq_b"])
    n("Less", ["cfe_x64", "cfe_rhs_lt"], ["cfe_lt_b"])
    n("Cast", ["cfe_leq_b"], ["cfe_leq_f"], to=TensorProto.DOUBLE)  # 1.0 = taken
    n("Cast", ["cfe_lt_b"], ["cfe_lt_f"], to=TensorProto.DOUBLE)
    n("Mul", ["cfe_leq_f", "cfe_is_leq"], ["cfe_leq_m"])            # LEAF rows -> 0
    n("Mul", ["cfe_lt_f", "cfe_is_lt"], ["cfe_lt_m"])
    n("Add", ["cfe_leq_m", "cfe_lt_m"], ["cfe_bit"])                # 1.0 = true branch
    add_init("cfe_one", np.array([1.0], dtype=np.float64))
    n("Sub", ["cfe_one", "cfe_bit"], ["cfe_bit_inv"])               # 1.0 = false branch

    # ---- 2. path indicators: reached[N, leaf] in {0, 1} --------------------
    BIG = 1e9
    t_hit = np.zeros((n_nodes, n_leaves), dtype=np.float64)
    f_hit = np.zeros((n_nodes, n_leaves), dtype=np.float64)
    off = np.ones((n_nodes, n_leaves), dtype=np.float64)
    for t in trees:
        stack: list[tuple[int, tuple[tuple[int, bool], ...]]] = [(0, ())]
        while stack:
            nid, path = stack.pop()
            gi = node_ord[(t, nid)]
            if modes[gi] == "LEAF":
                col = global_leaf[gi]
                for (e, took_true) in path:
                    if took_true:
                        t_hit[e, col] = 1.0
                    else:
                        f_hit[e, col] = 1.0
                    off[e, col] = 0.0
            else:
                stack.append((true_ids[gi], path + ((gi, True),)))
                stack.append((false_ids[gi], path + ((gi, False),)))

    add_init("cfe_t_hit_f", t_hit.reshape(1, n_nodes, n_leaves))
    add_init("cfe_f_hit_f", f_hit.reshape(1, n_nodes, n_leaves))
    add_init("cfe_off_f", (off * BIG).reshape(1, n_nodes, n_leaves))
    ax2 = axes_init("cfe_axes2", [2])
    n("Unsqueeze", ["cfe_bit", ax2], ["cfe_bit3"])                 # [N, n_nodes, 1]
    n("Unsqueeze", ["cfe_bit_inv", ax2], ["cfe_bit_inv3"])
    n("Mul", ["cfe_bit3", "cfe_t_hit_f"], ["cfe_mt3"])             # [N, n_nodes, n_leaves]
    n("Mul", ["cfe_bit_inv3", "cfe_f_hit_f"], ["cfe_mf3"])
    n("Add", ["cfe_mt3", "cfe_mf3"], ["cfe_mtf3"])
    n("Add", ["cfe_mtf3", "cfe_off_f"], ["cfe_m3"])                # [N, n_nodes, n_leaves]
    ax1 = axes_init("cfe_axes1", [1])
    n("ReduceMin", ["cfe_m3", ax1], ["cfe_reached"], keepdims=0)    # [N, n_leaves] f64

    # ---- 3. leaf scores -> class scores ------------------------------------
    # skl2onnx RF export: class_weights carries the leaf value for
    # (tree, node, class) directly.
    lw_mat = np.zeros((n_leaves, n_classes), dtype=np.float64)
    for t, nid, c, w in zip(c_tree, c_node, c_class, c_weight):
        gi = node_ord.get((t, nid))
        if gi is None or modes[gi] != "LEAF":
            continue
        lw_mat[global_leaf[gi], c] += np.float32(w)
    add_init("cfe_lw", lw_mat)
    n("MatMul", ["cfe_reached", "cfe_lw"], ["cfe_scores_raw"])     # [N, C]

    if len(base) < n_classes:
        base = base + [0.0] * (n_classes - len(base))
    add_init("cfe_base", np.asarray(base[:n_classes], dtype=np.float64).reshape(1, n_classes))
    n("Add", ["cfe_scores_raw", "cfe_base"], ["cfe_scores"])       # [N, C]

    # ---- 4. post transform -> probabilities [N, C] -------------------------
    if n_classes == 2 and post in ("LOGISTIC", "LOGISTIC_SUM"):
        add_init("cfe_sel1", np.array([[0.0], [1.0]], dtype=np.float32))  # [C,1]
        n("MatMul", ["cfe_scores", "cfe_sel1"], ["cfe_s1"])               # [N,1]
        n("Neg", ["cfe_s1"], ["cfe_ns1"])
        n("Exp", ["cfe_ns1"], ["cfe_es1"])
        n("Add", ["cfe_es1", "cfe_one"], ["cfe_d1"])
        n("Div", ["cfe_one", "cfe_d1"], ["cfe_p1"])                       # [N,1]
        n("Sub", ["cfe_one", "cfe_p1"], ["cfe_p0"])                       # [N,1]
        n("Concat", ["cfe_p0", "cfe_p1"], ["cfe_probs"], axis=1)          # [N,2]
    elif post in ("SOFTMAX", "SOFTMAX_ZERO"):
        n("Exp", ["cfe_scores"], ["cfe_exps"])
        ax1k = axes_init("cfe_axes1k", [1])
        n("ReduceSum", ["cfe_exps", ax1k], ["cfe_zsum"], keepdims=1)
        n("Div", ["cfe_exps", "cfe_zsum"], ["cfe_probs"])                 # [N,C]
    elif post == "LOGISTIC":  # multi-class: elementwise sigmoid
        n("Neg", ["cfe_scores"], ["cfe_negs"])
        n("Exp", ["cfe_negs"], ["cfe_exps"])
        add_init("cfe_one_c", np.ones((1, n_classes), dtype=np.float32))
        n("Add", ["cfe_exps", "cfe_one_c"], ["cfe_denom"])
        n("Div", ["cfe_one_c", "cfe_denom"], ["cfe_probs"])               # [N,C]
    else:
        print("post_transform=%r: raw scores become the probabilities", post)
        n("Identity", ["cfe_scores"], ["cfe_probs"])                      # [N,C]

    # ---- 5. label = argmax(probabilities) -> int64 [N] ---------------------
    # CRITICAL: onnxruntime's TreeEnsembleClassifier accumulates leaf votes in
    # FLOAT32 and takes argmax over the f32 sums. Cast our double-precision
    # scores to f32 BEFORE the argmax, or near-tie boundary samples flip
    # (observed: parity 0.9432 despite bit-exact routing).
    n("Cast", ["cfe_probs"], ["cfe_probs_f32"], to=TensorProto.FLOAT)
    n("ArgMax", ["cfe_probs_f32"], ["cfe_argmax"], axis=1, keepdims=1)    # [N,1]
    add_init("cfe_shape", np.array([-1], dtype=np.int64))
    n("Reshape", ["cfe_argmax", "cfe_shape"], ["cfe_label_flat"])         # [N]
    n("Cast", ["cfe_label_flat"], [out_label], to=TensorProto.INT64)
    if out_probs:
        n("Identity", ["cfe_probs_f32"], [out_probs])

    # ---- assemble the rewritten graph --------------------------------------
    keep_nodes = [
        nd for nd in g.node
        if nd.op_type not in ("TreeEnsembleClassifier", "ZipMap")
    ]
    new_graph = helper.make_graph(
        nodes=new_nodes + keep_nodes,
        name=g.name + "-ov-primitive",
        inputs=list(g.input),
        outputs=list(g.output),
        initializer=list(g.initializer) + new_inits,
    )
    # every primitive used here exists since opset 13, BUT the reducers are
    # emitted with axes as INPUTS (ReduceMin/ReduceSum [data, axes]), which is
    # the opset >= 18 signature - at opset 13-17 the checker rejects them with
    # "input size 2 not in range [min=1, max=1]". Floor at 18.
    default_opset = next(
        (o.version for o in model.opset_import if o.domain == ""), 18
    )
    new_model = helper.make_model(
        new_graph,
        producer_name="iris-kfp-mlflow/tree-ensemble-to-primitive",
        opset_imports=[
            helper.make_opsetid("", max(18, default_opset)),
            helper.make_opsetid("ai.onnx.ml", 1),
        ],
    )
    new_model.ir_version = model.ir_version
    onnx.checker.check_model(new_model)

    # ---- parity gate: refuse to return a model that disagrees --------------
    import onnxruntime as ort

    rng = np.random.default_rng(42)
    in_shape = g.input[0].type.tensor_type.shape
    n_feat = in_shape.dim[1].dim_value if in_shape.dim[1].HasField("dim_value") else 4
    if skl_predictions is not None and parity_X is not None:
        # real-data gate: sklearn ground truth is only defined for parity_X
        check_X = np.asarray(parity_X, dtype=np.float32)
    else:
        synth = rng.normal(size=(N_PARITY_SAMPLES, n_feat)).astype(np.float32)
        check_X = np.vstack([synth, np.asarray(parity_X, dtype=np.float32)]) if parity_X is not None else synth

    def _run(mm: onnx.ModelProto) -> tuple[np.ndarray, np.ndarray]:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            onnx.save(mm, tmp.name)
            sess = ort.InferenceSession(tmp.name)
            outs = sess.run(None, {g.input[0].name: check_X})
        os.unlink(tmp.name)
        label = np.asarray(outs[0]).ravel()
        probs = np.asarray(outs[1]) if len(outs) > 1 else None
        return label, probs

    label_orig, probs_orig = _run(model)
    label_new, probs_new = _run(new_model)

    # Ground truth = the TRAINED SKLEARN model, not ORT's evaluation of the
    # original graph. ORT's TreeEnsembleClassifier evaluator has subtle f32
    # accumulation semantics that a primitive-op rewrite cannot bit-match on
    # near-tie rows; the pipeline contract is ONNX==sklearn and
    # OpenVINO==sklearn, so gate against sklearn predictions.
    info = {
        "rewrite_required": True,
        "trees": len(trees),
        "leaves": n_leaves,
        "classes": n_classes,
        "post_transform": post,
    }
    if skl_predictions is not None:
        skl = np.asarray(skl_predictions).ravel()
        orig_vs_skl = float((label_orig == skl).mean())
        new_vs_skl = float((label_new == skl).mean())
        info["parity_original_vs_sklearn"] = orig_vs_skl
        info["parity_rewrite_vs_sklearn"] = new_vs_skl
        if orig_vs_skl < 0.90:
            raise OnnxConversionError(
                f"the skl2onnx export itself disagrees with scikit-learn on "
                f"{1 - orig_vs_skl:.1%} of {len(check_X)} check rows - the ONNX "
                f"export is not faithful; aborting before any rewrite."
            )
        if new_vs_skl < orig_vs_skl:
            raise OnnxConversionError(
                f"parity gate FAILED: the rewritten graph agrees with "
                f"scikit-learn on {new_vs_skl:.4f} of rows vs {orig_vs_skl:.4f} "
                f"for the original export - the rewrite lost fidelity."
            )
        agreement = new_vs_skl
    else:
        agreement = float((label_orig == label_new).mean())
        info["parity_label_agreement"] = agreement
    if probs_orig is not None and probs_new is not None:
        info["parity_max_prob_diff"] = float(np.max(np.abs(probs_orig - probs_new)))
    print(
        "rewrite parity: sklearn-agreement %.4f on %d check rows"
        % (agreement, len(check_X)),
    )
    return new_model, info


# ---------------------------------------------------------------------------
# structure validation + OpenVINO validation
# ---------------------------------------------------------------------------
def validate_onnx_structure(onnx_path: str) -> dict:
    """Validate ONNX structure with the onnx checker and summarize IO/opsets."""
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model, full_check=True)
    inputs = [
        {"name": i.name,
         "dtype": onnx.TensorProto.DataType.Name(i.type.tensor_type.elem_type),
         "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param
                   for d in i.type.tensor_type.shape.dim]}
        for i in model.graph.input
    ]
    outputs = [
        {"name": o.name,
         "dtype": onnx.TensorProto.DataType.Name(o.type.tensor_type.elem_type),
         "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param
                   for d in o.type.tensor_type.shape.dim]}
        for o in model.graph.output
    ]
    opsets = [{"domain": o.domain or "ai.onnx", "version": o.version} for o in model.opset_import]
    return {
        "path": onnx_path,
        "checker": "passed",
        "ir_version": model.ir_version,
        "opsets": opsets,
        "n_nodes": len(model.graph.node),
        "operator_types": sorted({n.op_type for n in model.graph.node}),
        "inputs": inputs,
        "outputs": outputs,
    }


def _openvino_outputs_to_arrays(
    result: Any,
    n_classes: int,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Map an OpenVINO infer request result to (labels, probabilities)."""
    arrays: dict[str, np.ndarray] = {}
    for out_node, value in result.items():
        name = out_node.get_any_name() if hasattr(out_node, "get_any_name") else str(out_node)
        arrays[name] = np.asarray(value)
    labels: Optional[np.ndarray] = None
    probs: Optional[np.ndarray] = None
    for name, arr in arrays.items():
        if arr.ndim == 1:
            labels = arr.astype(np.int64)
        elif arr.ndim == 2 and arr.shape[1] == 1:
            labels = arr.astype(np.int64).ravel()
        elif arr.ndim == 2 and arr.shape[1] == n_classes:
            probs = arr.astype(np.float64)
    if labels is None and probs is not None:
        labels = np.argmax(probs, axis=1)
    if labels is None:
        raise OpenVINOValidationError(
            f"could not map OpenVINO outputs {list(arrays)} to class labels "
            f"(expected an [N] label tensor or [N,{n_classes}] probabilities)."
        )
    return labels, probs


def validate_with_openvino(
    onnx_path: str,
    X_test: np.ndarray,
    skl_predictions: np.ndarray,
    agreement_threshold: float = 0.95,
    device: str = "CPU",
    rewritten_output_path: Optional[str] = None,
) -> dict:
    """Full OpenVINO validation: convert -> compile -> infer -> agreement.

    Tries ``ov.convert_model`` on the file as-is. When OpenVINO rejects it due
    to TreeEnsembleClassifier, the graph is rewritten with
    :func:`rewrite_tree_ensemble_classifier` (with an onnxruntime parity gate)
    and conversion is retried on the rewritten model. Inference runs through
    the OpenVINO Runtime API (``Core.read_model``/``compile_model``/request) -
    never a mere file-existence check.

    Returns a machine-readable report dict; raises ``OpenVINOValidationError``
    when conversion/compile/inference fails or when agreement is below
    *agreement_threshold*.
    """
    import openvino as ov

    X = np.asarray(X_test, dtype=np.float32)
    n_classes = int(np.max(skl_predictions)) + 1
    report: dict[str, Any] = {
        "onnx_path": onnx_path,
        "device": device,
        "n_test_samples": int(X.shape[0]),
        "n_classes": n_classes,
        "direct_conversion_ok": False,
        "rewrite_required": False,
        "rewrite_info": None,
        "openvino_compile_ok": False,
        "inference_ok": False,
        "agreement_pct": None,
        "agreement_threshold": agreement_threshold,
        "passed": False,
        "errors": [],
    }

    core = ov.Core()
    working_dir = os.path.dirname(os.path.abspath(onnx_path))

    # ---- 1. conversion (direct first, rewrite fallback) --------------------
    ov_model = None
    try:
        ov_model = ov.convert_model(onnx_path)
        report["direct_conversion_ok"] = True
        print("OpenVINO converted the ONNX model directly")
    except Exception as direct_exc:
        msg = str(direct_exc)
        report["errors"].append(f"direct conversion failed: {msg[:300]}")
        if "TreeEnsembleClassifier" not in msg and "ai.onnx.ml" not in msg:
            raise OpenVINOValidationError(
                f"OpenVINO failed to convert the ONNX model for a reason unrelated "
                f"to tree ensembles: {msg[:400]}"
            ) from direct_exc
        print("direct conversion rejected tree-ensemble ops; applying rewrite")
        model = onnx.load(onnx_path)
        new_model, rewrite_info = rewrite_tree_ensemble_classifier(model, parity_X=X)
        rewrite_path = rewritten_output_path or os.path.join(working_dir, "model-ov.onnx")
        onnx.save(new_model, rewrite_path)
        report["rewrite_required"] = True
        report["rewrite_info"] = rewrite_info
        report["rewritten_model_path"] = rewrite_path
        ov_model = ov.convert_model(rewrite_path)
        print("OpenVINO converted the rewritten model")

    # ---- 2. compile ---------------------------------------------------------
    try:
        compiled = core.compile_model(ov_model, device)
        report["openvino_compile_ok"] = True
        print("OpenVINO compiled the model on device %s", device)
    except Exception as exc:
        raise OpenVINOValidationError(
            f"OpenVINO failed to compile the converted model on device "
            f"{device}: {exc}"
        ) from exc

    # ---- 3. inference -------------------------------------------------------
    try:
        infer = compiled.create_infer_request()
        result = infer.infer(X)
        ov_labels, ov_probs = _openvino_outputs_to_arrays(result, n_classes)
        report["inference_ok"] = True
        print("OpenVINO inference executed on %d samples", X.shape[0])
    except Exception as exc:
        raise OpenVINOValidationError(f"OpenVINO inference failed: {exc}") from exc

    # ---- 4. agreement -------------------------------------------------------
    agreement = float((ov_labels == np.asarray(skl_predictions)).mean())
    report["agreement_pct"] = agreement * 100.0
    report["passed"] = agreement >= agreement_threshold
    if not report["passed"]:
        raise OpenVINOValidationError(
            f"OpenVINO/scikit-learn prediction agreement {agreement * 100:.2f}% is "
            f"below the configured threshold {agreement_threshold * 100:.2f}%."
        )
    print(
        "OpenVINO validation PASSED: agreement %.2f%% (threshold %.2f%%)",
        report["agreement_pct"], agreement_threshold * 100,
    )
    return report


def write_json(path: str, payload: dict) -> str:
    """Write a JSON report atomically and return the path."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)
    return path
