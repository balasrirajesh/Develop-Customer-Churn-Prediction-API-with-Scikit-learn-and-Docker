"""Model training, evaluation, serialization, and inference logic."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.utils import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    format_prediction_response,
    get_data_path,
    get_model_path,
    prepare_features_dataframe,
)

logger = logging.getLogger(__name__)


def load_data(filepath: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the Telco Customer Churn CSV and clean numeric fields."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    # Blank strings in TotalCharges (for tenure == 0) are coerced to NaN for pipeline imputation.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    )

    missing_total = int(df["TotalCharges"].isna().sum())
    logger.info("Loaded dataset from %s with shape %s (TotalCharges NaNs: %d)", path, df.shape, missing_total)
    return df


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Build the unified preprocessing and classification scikit-learn pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compute classification metrics on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    pos_index = _get_positive_class_index(pipeline)
    y_prob = pipeline.predict_proba(X_test)[:, pos_index]

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }


def train_and_save_model(
    df: pd.DataFrame | None = None,
    model_path: str | Path | None = None,
    data_path: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Split data, train the churn pipeline, evaluate it, and persist it to disk."""
    resolved_data_path = Path(data_path) if data_path is not None else get_data_path()
    resolved_model_path = Path(model_path) if model_path is not None else get_model_path()

    dataset = df.copy() if df is not None else load_data(resolved_data_path)
    if ID_COLUMN in dataset.columns:
        dataset = dataset.drop(columns=[ID_COLUMN])

    X = dataset[FEATURE_COLUMNS].copy()
    y = dataset[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Target column 'Churn' must contain only 'Yes' and 'No' values.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    metrics = evaluate_model(pipeline, X_test, y_test)
    print("Model Evaluation Metrics (Test Set):")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")
    print(f"  F1-score : {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")

    resolved_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, resolved_model_path)
    print(f"Saved trained pipeline to {resolved_model_path}")

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "model_path": str(resolved_model_path),
    }


def load_model(model_path: str | Path | None = None) -> Pipeline:
    """Load a persisted scikit-learn pipeline from disk."""
    resolved_path = Path(model_path) if model_path is not None else get_model_path()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Serialized model not found at {resolved_path}")
    return joblib.load(resolved_path)


def _get_positive_class_index(pipeline: Pipeline) -> int:
    """Return the column index in predict_proba corresponding to churn ('Yes' / 1)."""
    classes = list(pipeline.classes_)
    if 1 in classes:
        return classes.index(1)
    if "Yes" in classes:
        return classes.index("Yes")
    return len(classes) - 1


def predict_churn(pipeline: Pipeline, customer_data: dict[str, Any]) -> dict[str, Any]:
    """Run churn inference for a single customer feature dictionary."""
    features_df = prepare_features_dataframe(customer_data)
    raw_pred = pipeline.predict(features_df)[0]
    pos_index = _get_positive_class_index(pipeline)
    churn_prob = float(pipeline.predict_proba(features_df)[0][pos_index])
    return format_prediction_response(raw_pred, churn_prob)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_and_save_model()

