"""Dataset loading and reporting helpers (usable inside KFP component bodies)."""

from __future__ import annotations

from typing import Any


def json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars to plain Python types."""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def load_csv_to_dataframe(csv_path: str):
    """Load a CSV into a DataFrame, normalizing known Iris column aliases."""
    import pandas as pd

    from utils.validation_utils import _normalize_columns

    frame = pd.read_csv(csv_path)
    return _normalize_columns(frame)


def dataframe_quality_report(df: Any) -> dict:
    """Return a JSON-serializable inspection report for an Iris-like frame."""
    target = "target"
    report: dict = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        "missing_values": {str(c): int(v) for c, v in df.isna().sum().items() if int(v) > 0},
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    if target in df.columns:
        counts = df[target].value_counts().sort_index()
        report["class_distribution"] = {str(k): int(v) for k, v in counts.items()}
        report["n_classes"] = int(counts.shape[0])
    try:
        report["describe"] = json_safe(df.describe().to_dict())
    except Exception:
        report["describe"] = {}
    return report
