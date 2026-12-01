"""KFP components for data preparation (fully self-contained, KFP standard).

Each component carries its complete code inside its function body - no
imports of local helper modules. KFP extracts the function source and ships
it inside the compiled pipeline.
"""

from kfp import dsl


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def download_from_s3(
    s3_bucket: str,
    s3_prefix: str,
    dataset_csv: dsl.Output[dsl.Dataset],
    dataset_source: dsl.Output[dsl.Artifact],
):
    """Resolve and download the Iris CSV from S3 (bucket + prefix parameters).

    Credentials come from the pod environment (IRSA workload identity on the
    task service account). Supports: exact object key, key without the .csv
    extension, a folder holding one CSV, or an object prefix holding several
    CSVs (lexicographically greatest = latest wins).
    """
    import boto3
    from botocore.config import Config

    def _client():
        return boto3.client(
            "s3",
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID") or None,
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY") or None,
            aws_session_token=os.environ.get("AWS_SESSION_TOKEN") or None,
            region_name=os.environ.get("AWS_REGION") or None,
            endpoint_url=os.environ.get("ML_PIPELINE_S3_ENDPOINT") or None,
            config=Config(retries={"max_attempts": 5, "mode": "adaptive"},
                          s3={"addressing_style": "path"}),
        )

    def _exists(c, b, k):
        try:
            c.head_object(Bucket=b, Key=k)
            return True
        except Exception:
            return False

    def _resolve(c, b, prefix):
        if not prefix:
            raise ValueError(
                "s3_prefix is empty. Provide the dataset object key or the "
                "folder/prefix that contains exactly one CSV dataset.")
        if _exists(c, b, prefix):
            return prefix
        if not prefix.endswith("/") and _exists(c, b, prefix + ".csv"):
            return prefix + ".csv"
        search = prefix if prefix.endswith("/") else prefix + "/"
        keys = []
        for page in c.get_paginator("list_objects_v2").paginate(Bucket=b, Prefix=search):
            keys += [o["Key"] for o in page.get("Contents", [])]
        csvs = [k for k in keys
                if k.lower().endswith(".csv") and not k.split("/")[-1].startswith("._")]
        if not csvs:
            if keys:
                raise ValueError(
                    f"objects exist under s3://{b}/{search} but none is a CSV: "
                    f"{keys[:5]}. Upload the dataset as .csv or set s3_prefix "
                    "to the exact object key.")
            raise ValueError(
                f"no objects found under s3://{b}/{search}. Verify bucket, "
                "prefix and credentials.")
        if len(csvs) == 1:
            return csvs[0]
        print("multiple CSVs under prefix; selecting latest:", max(csvs))
        return max(csvs)

    import os

    if not s3_bucket:
        raise ValueError("s3_bucket parameter is empty.")

    c = _client()
    key = _resolve(c, s3_bucket, s3_prefix)
    print("resolved object key:", key)
    try:
        c.download_file(s3_bucket, key, dataset_csv.path)
    except Exception as exc:
        code = ""
        if hasattr(exc, "response") and isinstance(getattr(exc, "response", None), dict):
            code = exc.response.get("Error", {}).get("Code", "")
        if code in ("AccessDenied", "403") or "AccessDenied" in str(exc):
            raise PermissionError(
                f"access denied reading s3://{s3_bucket}/{s3_prefix}. Check the "
                "IRSA role / S3 credentials policy for the bucket.") from exc
        if code in ("NoSuchBucket", "404") or "NoSuchBucket" in str(exc):
            raise FileNotFoundError(
                f"bucket {s3_bucket!r} does not exist (or the credentials "
                "cannot see it). Verify s3_bucket and the endpoint.") from exc
        raise

    size = os.path.getsize(dataset_csv.path)
    if size == 0:
        raise ValueError(f"downloaded object s3://{s3_bucket}/{key} is empty.")
    print("downloaded s3://%s/%s (%d bytes)" % (s3_bucket, key, size))

    # data provenance: what the model was trained on
    import json

    source = {
        "source_type": "s3",
        "s3_bucket": s3_bucket,
        "s3_prefix": s3_prefix,
        "s3_key": key,
        "s3_uri": f"s3://{s3_bucket}/{key}",
        "object_size_bytes": int(size),
    }
    with open(dataset_source.path, "w", encoding="utf-8") as h:
        json.dump(source, h, indent=2)
    print("dataset source:", source["s3_uri"])


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def inspect_and_validate_dataset(
    dataset_csv: dsl.Input[dsl.Dataset],
    validation_report: dsl.Output[dsl.Artifact],
):
    """Inspect shape/dtypes/missing/duplicates/class balance; enforce the schema.

    Fails the component when the dataset violates the Iris contract. Never
    substitutes a built-in dataset.
    """
    import json
    import pandas as pd

    REQUIRED_FEATURES = [
        "sepal length (cm)", "sepal width (cm)",
        "petal length (cm)", "petal width (cm)",
    ]
    REQUIRED_TARGET = "target"
    VALID_LABELS = ["setosa", "versicolor", "virginica"]

    def _normalize(df):
        df = df.copy()
        rename = {}
        has_target = REQUIRED_TARGET in df.columns
        for col in df.columns:
            if not isinstance(col, str):
                continue
            s = col.strip()
            if s in ("Sepal-Length", "Sepal.Length"):
                rename[col] = REQUIRED_FEATURES[0]
            elif s in ("Petal-Length", "Petal.Length"):
                rename[col] = REQUIRED_FEATURES[2]
            elif s in ("Sepal-Width", "Sepal.Width"):
                rename[col] = REQUIRED_FEATURES[1]
            elif s in ("Petal-Width", "Petal.Width"):
                rename[col] = REQUIRED_FEATURES[3]
            elif s in ("species", "class", "variety", "label") and not has_target:
                rename[col] = REQUIRED_TARGET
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

    def _encode(df):
        targets = set(df[REQUIRED_TARGET].dropna().unique().tolist())
        if any(isinstance(t, str) for t in targets):
            mapping = {n: i for i, n in enumerate(VALID_LABELS)}
            df = df.copy()
            df[REQUIRED_TARGET] = (df[REQUIRED_TARGET].astype(str)
                                   .str.strip().str.lower().map(mapping))
            if df[REQUIRED_TARGET].isna().any():
                raise ValueError(
                    "target values could not be mapped to 0/1/2 codes: "
                    + str(sorted(set(df.loc[df[REQUIRED_TARGET].isna(),
                                            REQUIRED_TARGET]))[:5]))
            df[REQUIRED_TARGET] = df[REQUIRED_TARGET].astype(int)
            return df, list(VALID_LABELS)
        max_code = int(df[REQUIRED_TARGET].max())
        if max_code >= 3:
            raise ValueError(
                f"integer target code {max_code} exceeds the 3-class contract.")
        return df, VALID_LABELS[:max_code + 1]

    df = pd.read_csv(dataset_csv.path)
    df = _normalize(df)
    if df.empty:
        raise ValueError("dataset is empty.")
    missing = [c for c in REQUIRED_FEATURES + [REQUIRED_TARGET] if c not in df.columns]
    if missing:
        raise ValueError(
            f"missing required columns {missing}. Found: {list(df.columns)}.")
    for col in REQUIRED_FEATURES + [REQUIRED_TARGET]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(
                f"column '{col}' is not numeric (dtype={df[col].dtype}).")
    df, class_names = _encode(df)
    dup = int(df.duplicated().sum())
    if dup:
        print("WARNING:", dup, "duplicate row(s) present; keeping them.")

    counts = df[REQUIRED_TARGET].value_counts().sort_index()
    report = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": dup,
        "class_distribution": {str(k): int(v) for k, v in counts.items()},
        "n_classes": int(counts.shape[0]),
        "class_names": class_names,
        "validation": "PASSED",
    }
    with open(validation_report.path, "w", encoding="utf-8") as h:
        json.dump(report, h, indent=2)
    print("dataset OK:", report["n_rows"], "rows,", report["n_classes"],
          "classes,", report["class_distribution"])


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def split_dataset(
    dataset_csv: dsl.Input[dsl.Dataset],
    train_dataset: dsl.Output[dsl.Dataset],
    test_dataset: dsl.Output[dsl.Dataset],
    validation_dataset: dsl.Output[dsl.Dataset],
    split_report: dsl.Output[dsl.Artifact],
    train_share: float = 0.70,
    validation_share: float = 0.15,
    random_seed: int = 42,
):
    """Three-way stratified split: train 70% / test 15% / validation 15%.

    Row fractions are runtime parameters; the remainder after train +
    validation goes to test.
    """
    import json
    import pandas as pd
    from sklearn.model_selection import train_test_split

    REQUIRED_FEATURES = [
        "sepal length (cm)", "sepal width (cm)",
        "petal length (cm)", "petal width (cm)",
    ]
    REQUIRED_TARGET = "target"
    VALID_LABELS = ["setosa", "versicolor", "virginica"]

    def _encode(df):
        targets = set(df[REQUIRED_TARGET].dropna().unique().tolist())
        if any(isinstance(t, str) for t in targets):
            mapping = {n: i for i, n in enumerate(VALID_LABELS)}
            df = df.copy()
            df[REQUIRED_TARGET] = (df[REQUIRED_TARGET].astype(str)
                                   .str.strip().str.lower().map(mapping))
            df[REQUIRED_TARGET] = df[REQUIRED_TARGET].astype(int)
            return df, list(VALID_LABELS)
        return df, VALID_LABELS[:int(df[REQUIRED_TARGET].max()) + 1]

    if not 0.0 < train_share < 1.0:
        raise ValueError(f"train_share must be in (0, 1); got {train_share}.")
    if not 0.0 < validation_share < 1.0:
        raise ValueError(f"validation_share must be in (0, 1); got {validation_share}.")
    if train_share + validation_share >= 1.0:
        raise ValueError("train_share + validation_share must be < 1.0.")

    df = pd.read_csv(dataset_csv.path)
    df, class_names = _encode(df)
    X, y = df[REQUIRED_FEATURES], df[REQUIRED_TARGET]

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=(1.0 - train_share), random_state=random_seed, stratify=y)
    val_of_rest = validation_share / (1.0 - train_share)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=(1.0 - val_of_rest),
        random_state=random_seed, stratify=y_rest)

    for frame, out in ((X_train, train_dataset), (X_val, validation_dataset),
                       (X_test, test_dataset)):
        pass
    train_df = X_train.copy(); train_df[REQUIRED_TARGET] = y_train.values
    val_df = X_val.copy(); val_df[REQUIRED_TARGET] = y_val.values
    test_df = X_test.copy(); test_df[REQUIRED_TARGET] = y_test.values
    train_df.to_csv(train_dataset.path, index=False)
    val_df.to_csv(validation_dataset.path, index=False)
    test_df.to_csv(test_dataset.path, index=False)

    def _dist(s):
        return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}

    report = {
        "train_share": train_share, "validation_share": validation_share,
        "test_share": round(1.0 - train_share - validation_share, 4),
        "random_seed": random_seed, "stratified": True,
        "train_rows": int(train_df.shape[0]),
        "validation_rows": int(val_df.shape[0]),
        "test_rows": int(test_df.shape[0]),
        "train_class_distribution": _dist(y_train),
        "validation_class_distribution": _dist(y_val),
        "test_class_distribution": _dist(y_test),
        "class_names": class_names, "feature_names": list(X.columns),
    }
    with open(split_report.path, "w", encoding="utf-8") as h:
        json.dump(report, h, indent=2)
    print("split done:", report["train_rows"], "train /",
          report["validation_rows"], "validation /",
          report["test_rows"], "test (seed", str(random_seed) + ")")
