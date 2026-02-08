from __future__ import annotations

import json
from pathlib import Path
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "results_loan_pipeline" / "best_model.joblib"
META_PATH = BASE_DIR / "results_loan_pipeline" / "model_metadata.json"

app = FastAPI(
    title="Loan Approval Classification API",
    description="Predicts whether a loan will be accepted (Approved) or rejected.",
    version="1.0.0",
)


def load_model_or_fail():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run classification_load_approval.py first."
        )
    return joblib.load(MODEL_PATH)


def load_metadata() -> dict:
    if not META_PATH.exists():
        return {}
    return json.loads(META_PATH.read_text(encoding="utf-8"))


try:
    model = load_model_or_fail()
except FileNotFoundError:
    model = None


class LoanRequest(BaseModel):
    no_of_dependents: int = Field(..., ge=0, le=20)
    income_annum: float = Field(..., ge=0)
    loan_amount: float = Field(..., ge=0)
    loan_term: int = Field(..., ge=1, le=600)
    cibil_score: float = Field(..., ge=300, le=900)
    residential_assets_value: float = Field(..., ge=0)
    commercial_assets_value: float = Field(..., ge=0)
    luxury_assets_value: float = Field(..., ge=0)
    bank_asset_value: float = Field(..., ge=0)
    education: Literal["Graduate", "Not Graduate"]
    self_employed: Literal["Yes", "No"]


class LoanResponse(BaseModel):
    prediction: Literal["Approved", "Rejected"]
    probability_approved: float = Field(..., ge=0.0, le=1.0)
    threshold: float


class BatchPredictionRequest(BaseModel):
    items: List[LoanRequest] = Field(..., min_length=1)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


@app.get("/", tags=["General"])
def root() -> dict:
    return {"message": "Loan Approval Classification API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=model is not None)


@app.get("/model-info", tags=["General"])
def model_info() -> dict:
    metadata = load_metadata()
    return {
        "model_path": str(MODEL_PATH),
        "metadata_available": bool(metadata),
        "metadata": metadata,
    }


def _predict_one(item: LoanRequest) -> LoanResponse:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train model first.")

    features = pd.DataFrame([item.model_dump()])
    proba_approved = float(model.predict_proba(features)[:, 1][0])
    prediction = "Approved" if proba_approved >= 0.5 else "Rejected"
    return LoanResponse(prediction=prediction, probability_approved=proba_approved, threshold=0.5)


@app.post("/predict", response_model=LoanResponse, tags=["Predictions"])
def predict(payload: LoanRequest) -> LoanResponse:
    return _predict_one(payload)


@app.post("/predict/batch", response_model=List[LoanResponse], tags=["Predictions"])
def predict_batch(payload: BatchPredictionRequest) -> List[LoanResponse]:
    return [_predict_one(item) for item in payload.items]
