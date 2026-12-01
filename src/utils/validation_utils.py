"""Dataset validation helpers shared by the data-preparation components."""

from __future__ import annotations

from typing import Any



REQUIRED_FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
REQUIRED_TARGET = "target"
# Class-label values accepted by the pipeline. The sklearn Iris encoding is
# 0/1/2; text labels are mapped to this encoding when seen.
VALID_CLASS_LABELS = ["setosa", "versicolor", "virginica"]
REQUIRED_COLUMNS = REQUIRED_FEATURES + [REQUIRED_TARGET]


class DatasetValidationError(ValueError):
    """Raised when the dataset does not satisfy the pipeline contract."""


def _normalize_columns(df: Any) -> Any:
    """Map known Iris column aliases onto canonical names, without duplication.

    Aliases (e.g. ``species``) are only renamed to ``target`` when no
    ``target`` column already exists - uploads often carry BOTH an integer
    ``target`` and a text ``species`` column, and renaming both onto one name
    would create duplicate column labels (df[col] then returns a DataFrame).
    """
    df = df.copy()
    rename: dict[str, str] = {}
    for col in df.columns:
        if not isinstance(col, str):
            continue
        stripped = col.strip()
        if stripped in ("Sepal-Length", "Sepal.Length"):
            rename[col] = REQUIRED_FEATURES[0]
        elif stripped in ("Petal-Length", "Petal.Length"):
            rename[col] = REQUIRED_FEATURES[2]
        elif stripped in ("Sepal-Width", "Sepal.Width"):
            rename[col] = REQUIRED_FEATURES[1]
        elif stripped in ("Petal-Width", "Petal.Width"):
            rename[col] = REQUIRED_FEATURES[3]
        elif stripped in ("species", "class", "variety", "label") \
                and REQUIRED_TARGET not in df.columns:
            rename[col] = REQUIRED_TARGET
    # drop redundant label columns only when the real target exists
    if rename:
        print("normalizing column aliases:", rename)
        df = df.rename(columns=rename)
    if REQUIRED_TARGET in df.columns:
        drop = [c for c in df.columns
                if isinstance(c, str) and c.strip().lower()
                in ("species", "class", "variety", "label")
                and c != REQUIRED_TARGET]
        if drop:
            print("dropping redundant label column(s):", drop)
            df = df.drop(columns=drop)
    return df


def check_schema(df: Any, context: str = "dataset") -> None:
    """Validate the Iris schema contract; raise DatasetValidationError on violation."""
    import pandas as pd

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"{context}: missing required columns {missing}. Found columns: "
            f"{list(df.columns)}. Required features: {REQUIRED_FEATURES}; "
            f"target column: '{REQUIRED_TARGET}'."
        )
    for col in REQUIRED_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DatasetValidationError(
                f"{context}: column '{col}' is not numeric (dtype={df[col].dtype}). "
                "The Iris contract requires numeric features and an integer "
                "target column."
            )


def check_target(df: Any, context: str = "dataset") -> None:
    """Validate that the target column holds a usable Iris label encoding."""
    targets = set(df[REQUIRED_TARGET].dropna().unique().tolist())
    numeric_targets = {t for t in targets if isinstance(t, (int, float)) and not isinstance(t, bool)}
    text_targets = targets - numeric_targets
    if text_targets and not numeric_targets:
        lowered = {str(t).strip().lower() for t in text_targets}
        unknown = lowered - set(VALID_CLASS_LABELS)
        if unknown:
            raise DatasetValidationError(
                f"{context}: unexpected target labels {sorted(unknown)}. "
                f"Accepted text labels: {VALID_CLASS_LABELS} or integer codes 0/1/2."
            )
        return
    if numeric_targets and not text_targets:
        codes = {int(t) for t in numeric_targets}
        unknown = codes - {0, 1, 2}
        if unknown:
            raise DatasetValidationError(
                f"{context}: unexpected integer target codes {sorted(unknown)}. "
                "Accepted codes: 0 (setosa), 1 (versicolor), 2 (virginica)."
            )
        return
    if targets:
        raise DatasetValidationError(
            f"{context}: target column mixes text labels {sorted(str(t) for t in text_targets)} "
            f"and integer codes {sorted(int(t) for t in numeric_targets)}. Use one encoding."
        )


def encode_target(df: Any, context: str = "dataset") -> tuple[Any, list[str]]:
    """Return (df, class_names) with the target coerced to 0/1/2 codes.

    Text labels (setosa/versicolor/virginica) are mapped through
    ``VALID_CLASS_LABELS``; integer codes pass through unchanged. The returned
    ``class_names`` list maps each numeric code to its label.
    """
    targets = set(df[REQUIRED_TARGET].dropna().unique().tolist())
    is_text = any(isinstance(t, str) for t in targets)
    if is_text:
        mapping = {name: idx for idx, name in enumerate(VALID_CLASS_LABELS)}
        df = df.copy()
        df[REQUIRED_TARGET] = (
            df[REQUIRED_TARGET].astype(str).str.strip().str.lower().map(mapping)
        )
        if df[REQUIRED_TARGET].isna().any():
            bad = df.loc[df[REQUIRED_TARGET].isna(), REQUIRED_TARGET]
            raise DatasetValidationError(
                f"{context}: target values could not be mapped to codes: "
                f"{sorted(set(bad))[:5]}"
            )
        df[REQUIRED_TARGET] = df[REQUIRED_TARGET].astype(int)
        return df, list(VALID_CLASS_LABELS)
    max_code = int(df[REQUIRED_TARGET].max())
    if max_code >= 3:
        raise DatasetValidationError(
            f"{context}: integer target code {max_code} exceeds the 3-class "
            "Iris contract."
        )
    return df, [VALID_CLASS_LABELS[i] for i in range(max_code + 1)]


def check_rows(df: Any, context: str = "dataset") -> None:
    """Fail early on empty frames and warn (not fail) on duplicates."""
    if df.empty:
        raise DatasetValidationError(f"{context}: dataset is empty.")
    if df.duplicated().sum() > 0:
        print('WARNING:', context, "%d duplicate row(s) present; keeping them" % int(df.duplicated().sum()))
