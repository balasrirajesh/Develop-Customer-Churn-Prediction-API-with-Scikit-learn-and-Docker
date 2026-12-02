"""Integration tests for the FastAPI churn prediction endpoints."""

from fastapi.testclient import TestClient

from app import main
from app.main import app

client = TestClient(app)

HIGH_RISK_PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 191.0,
}

LOW_RISK_PAYLOAD = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 65,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 55.2,
    "TotalCharges": 3588.0,
}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}


def test_predict_valid_high_risk_customer():
    response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"prediction", "probability"}
    assert body["prediction"] == "Yes"
    assert isinstance(body["probability"], float)
    assert 0.5 <= body["probability"] <= 1.0


def test_predict_valid_low_risk_customer():
    response = client.post("/predict", json=LOW_RISK_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"prediction", "probability"}
    assert body["prediction"] == "No"
    assert isinstance(body["probability"], float)
    assert 0.0 <= body["probability"] < 0.5


def test_predict_missing_required_field_returns_422():
    incomplete = dict(HIGH_RISK_PAYLOAD)
    del incomplete["tenure"]

    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_invalid_data_types_return_422():
    # String provided for integer field
    bad_tenure = dict(HIGH_RISK_PAYLOAD)
    bad_tenure["tenure"] = "twelve"
    assert client.post("/predict", json=bad_tenure).status_code == 422

    # Stringified integer provided for strict int field
    string_int_tenure = dict(HIGH_RISK_PAYLOAD)
    string_int_tenure["tenure"] = "12"
    assert client.post("/predict", json=string_int_tenure).status_code == 422

    # Integer provided for string field
    bad_gender = dict(HIGH_RISK_PAYLOAD)
    bad_gender["gender"] = 1
    assert client.post("/predict", json=bad_gender).status_code == 422

    # Negative numeric field
    bad_charges = dict(HIGH_RISK_PAYLOAD)
    bad_charges["MonthlyCharges"] = -10.0
    assert client.post("/predict", json=bad_charges).status_code == 422


def test_predict_internal_error_returns_500(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated inference error")

    monkeypatch.setattr(main, "predict_churn", _boom)
    response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert response.status_code == 500
    assert "detail" in response.json()

