"""KFP component for model training (fully self-contained, KFP standard)."""

from kfp import dsl


@dsl.component(
    base_image="registry.redhat.io/rhoai/odh-pipeline-runtime-datascience-cpu-py312-rhel9:v3.5.4-1795069771",
)
def train_model(
    train_dataset: dsl.Input[dsl.Dataset],
    model: dsl.Output[dsl.Model],
    training_metadata: dsl.Output[dsl.Artifact],
    n_estimators: int = 100,
    max_depth: int = 0,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    random_state: int = 42,
):
    """Train a RandomForestClassifier with runtime hyperparameters.

    ``max_depth<=0`` maps to ``None`` (unlimited). Emits a joblib bundle
    (model + feature names + class mapping + hyperparameters) and JSON
    training metadata.
    """
    import json
    import time

    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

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

    df = pd.read_csv(train_dataset.path)
    df, class_names = _encode(df)
    X, y = df[REQUIRED_FEATURES], df[REQUIRED_TARGET]

    effective_max_depth = None if max_depth <= 0 else int(max_depth)
    hyperparameters = {
        "n_estimators": int(n_estimators),
        "max_depth": effective_max_depth,
        "min_samples_split": int(min_samples_split),
        "min_samples_leaf": int(min_samples_leaf),
        "random_state": int(random_state),
    }
    print("training RandomForestClassifier with", hyperparameters)

    start = time.monotonic()
    clf = RandomForestClassifier(**hyperparameters)
    clf.fit(X, y.values.ravel())
    duration = time.monotonic() - start
    print("training finished in %.2fs" % duration)

    joblib.dump({
        "model": clf,
        "feature_names": list(X.columns),
        "class_names": class_names,
        "hyperparameters": hyperparameters,
    }, model.path)

    metadata = {
        "algorithm": "RandomForestClassifier",
        "hyperparameters": hyperparameters,
        "training_dataset_size": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": len(class_names),
        "class_names": class_names,
        "feature_names": list(X.columns),
        "training_duration_seconds": round(duration, 4),
    }
    with open(training_metadata.path, "w", encoding="utf-8") as h:
        json.dump(metadata, h, indent=2)
    print("model saved to", model.path)
