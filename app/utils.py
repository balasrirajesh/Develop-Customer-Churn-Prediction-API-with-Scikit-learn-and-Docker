"""Shared constants and helper functions for data loading and API formatting."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DEFAULT_MODEL_PATH = Path("models/churn_pipeline.joblib")

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_FEATURES: list[str] = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def get_data_path() -> Path:
    """Return the dataset file path from environment or default."""
    return Path(os.getenv("DATA_PATH", str(DEFAULT_DATA_PATH)))


def get_model_path() -> Path:
    """Return the serialized pipeline file path from environment or default."""
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def prepare_features_dataframe(
    records: dict[str, Any] | list[dict[str, Any]],
) -> pd.DataFrame:
    """Convert customer record(s) into a DataFrame aligned with model features."""
    rows = [records] if isinstance(records, dict) else list(records)
    df = pd.DataFrame(rows)

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")

    df = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def format_prediction_response(
    prediction: int | str,
    probability: float,
) -> dict[str, Any]:
    """Normalize model output into the API response schema."""
    if isinstance(prediction, str):
        label = prediction
    else:
        label = "Yes" if int(prediction) == 1 else "No"

    return {
        "prediction": label,
        "probability": round(float(probability), 4),
    }

