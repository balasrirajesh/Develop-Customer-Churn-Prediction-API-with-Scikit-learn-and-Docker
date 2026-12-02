"""Unit tests for data loading, pipeline training, serialization, and inference."""

from pathlib import Path

import numpy as np

from app.model import load_data, load_model, predict_churn, train_and_save_model
from app.utils import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


def test_load_data_cleans_total_charges():
    df = load_data(DEFAULT_DATA_PATH)
    assert df.shape == (7043, 21)
    assert np.issubdtype(df["TotalCharges"].dtype, np.number)
    assert int(df["TotalCharges"].isna().sum()) == 11
    assert set(df["Churn"].unique()) == {"Yes", "No"}


def test_train_and_save_model_persists_pipeline(tmp_path: Path):
    model_file = tmp_path / "test_churn_pipeline.joblib"
    result = train_and_save_model(model_path=model_file, data_path=DEFAULT_DATA_PATH)

    assert model_file.exists()
    metrics = result["metrics"]
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0

    loaded = load_model(model_file)
    assert "preprocessor" in loaded.named_steps
    assert "classifier" in loaded.named_steps


def test_predict_churn_returns_expected_format():
    pipeline = load_model(DEFAULT_MODEL_PATH)
    prediction = predict_churn(pipeline, SAMPLE_CUSTOMER)

    assert set(prediction.keys()) == {"prediction", "probability"}
    assert prediction["prediction"] in {"Yes", "No"}
    assert isinstance(prediction["probability"], float)
    assert 0.0 <= prediction["probability"] <= 1.0


def test_pipeline_handles_missing_total_charges_and_unseen_category():
    pipeline = load_model(DEFAULT_MODEL_PATH)
    edge_customer = dict(SAMPLE_CUSTOMER)
    edge_customer["TotalCharges"] = None
    edge_customer["PaymentMethod"] = "Cryptocurrency"

    prediction = predict_churn(pipeline, edge_customer)
    assert prediction["prediction"] in {"Yes", "No"}
    assert 0.0 <= prediction["probability"] <= 1.0

