"""FastAPI application serving the Telco Customer Churn prediction pipeline."""

from __future__ import annotations

import logging
import math
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, BeforeValidator, Field, StrictInt, StrictStr
from sklearn.pipeline import Pipeline

from app.model import load_model, predict_churn

logger = logging.getLogger(__name__)


def _validate_non_negative_number(value: Any) -> float:
    """Reject strings, booleans, and non-finite values while accepting ints and floats."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Value must be a numeric int or float.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("Value must be a finite number.")
    return num


NonNegativeFloat = Annotated[float, BeforeValidator(_validate_non_negative_number), Field(ge=0)]
NonEmptyStrictStr = Annotated[StrictStr, Field(min_length=1)]


class CustomerData(BaseModel):
    """Validated input schema matching the Telco Customer Churn feature set."""

    gender: NonEmptyStrictStr
    SeniorCitizen: Annotated[StrictInt, Field(ge=0, le=1)]
    Partner: NonEmptyStrictStr
    Dependents: NonEmptyStrictStr
    tenure: Annotated[StrictInt, Field(ge=0)]
    PhoneService: NonEmptyStrictStr
    MultipleLines: NonEmptyStrictStr
    InternetService: NonEmptyStrictStr
    OnlineSecurity: NonEmptyStrictStr
    OnlineBackup: NonEmptyStrictStr
    DeviceProtection: NonEmptyStrictStr
    TechSupport: NonEmptyStrictStr
    StreamingTV: NonEmptyStrictStr
    StreamingMovies: NonEmptyStrictStr
    Contract: NonEmptyStrictStr
    PaperlessBilling: NonEmptyStrictStr
    PaymentMethod: NonEmptyStrictStr
    MonthlyCharges: NonNegativeFloat
    TotalCharges: NonNegativeFloat


class PredictionResponse(BaseModel):
    """Response schema returned by POST /predict."""

    prediction: str
    probability: float


def _load_pipeline_safely() -> Pipeline | None:
    """Attempt to load the trained pipeline, logging any failure without crashing import."""
    try:
        return load_model()
    except Exception as exc:  # pragma: no cover - defensive startup handling
        logger.error("Failed to load churn prediction pipeline: %s", exc)
        return None


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the serialized scikit-learn pipeline once at application startup."""
    application.state.pipeline = _load_pipeline_safely()
    yield


app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="RESTful API for real-time customer churn prediction using a scikit-learn pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)

# Preload at module initialization so bare TestClient(app) usage also has the model ready.
app.state.pipeline = _load_pipeline_safely()


def _get_pipeline() -> Pipeline:
    """Return the loaded pipeline from app state or load it on demand."""
    pipeline: Pipeline | None = getattr(app.state, "pipeline", None)
    if pipeline is None:
        pipeline = load_model()
        app.state.pipeline = pipeline
    return pipeline


@app.get("/", summary="Service metadata")
def root() -> dict[str, str]:
    """Return basic service info."""
    return {
        "service": "Telco Customer Churn Prediction API",
        "status": "ok",
        "docs": "/docs",
    }


@app.get("/health", summary="Health check")
def health_check() -> dict[str, Any]:
    """Report application and model readiness."""
    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model pipeline is not loaded.",
        )
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict", response_model=PredictionResponse, summary="Predict customer churn")
def predict(customer: CustomerData) -> PredictionResponse:
    """Predict whether a customer will churn and return the churn probability."""
    try:
        pipeline = _get_pipeline()
        result = predict_churn(pipeline, customer.model_dump())
        return PredictionResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during churn prediction.",
        ) from exc

