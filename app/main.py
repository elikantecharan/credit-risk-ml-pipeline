"""FastAPI inference service and web UI for the Credit Risk ML pipeline."""

import os
from typing import Any, Dict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("CREDIT_MODEL_PATH", "models/credit_risk_model.joblib")
UI_PATH = os.path.join(os.path.dirname(__file__), "static", "index.html")

app = FastAPI(
    title="Credit Risk Prediction API",
    version="1.0.0",
    description="Serves default-probability predictions from the trained scikit-learn credit risk pipeline.",
)


class CreditApplication(BaseModel):
    """Input features matching the OpenML German Credit (credit-g) schema."""

    features: Dict[str, Any] = Field(
        ...,
        min_length=1,
        description="Mapping of feature names to applicant values matching the training dataset schema.",
    )


class PredictionResponse(BaseModel):
    default_probability: float
    prediction: int
    risk_tier: str


def _load_model():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model artifact not found at '{MODEL_PATH}'. "
                "Run `python -m src.train` (or the Colab notebook) first."
            ),
        )
    return joblib.load(MODEL_PATH)


def classify_risk_tier(probability: float) -> str:
    if probability >= 0.6:
        return "High"
    if probability >= 0.3:
        return "Medium"
    return "Low"


@app.get("/", include_in_schema=False)
def serve_ui():
    if not os.path.exists(UI_PATH):
        raise HTTPException(status_code=404, detail="UI file not found.")
    return FileResponse(UI_PATH)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": os.path.exists(MODEL_PATH),
        "model_path": MODEL_PATH,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(application: CreditApplication) -> PredictionResponse:
    pipeline = _load_model()
    input_df = pd.DataFrame([application.features])
    try:
        probability = float(pipeline.predict_proba(input_df)[0][1])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid input features: {exc}") from exc

    return PredictionResponse(
        default_probability=round(probability, 4),
        prediction=int(probability >= 0.5),
        risk_tier=classify_risk_tier(probability),
    )
