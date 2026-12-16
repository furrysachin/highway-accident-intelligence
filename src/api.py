from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path("artifacts/severity_model.joblib")
META_PATH = Path("artifacts/evaluation.json")
CHAINAGE = "Accident_Location_A_Chainage_km"

app = FastAPI(
    title="Indian Highway Accident Severity API",
    version="1.1.0",
    description="Retrospective severity-class estimation for research and education.",
)
origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(..., description="Feature values matching the training schema.")


def get_model():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact is not available. Check the Render build logs.")
    return joblib.load(MODEL_PATH)


@app.get("/")
def root():
    return {"service": "Indian Highway Accident Intelligence API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.get("/metadata")
def metadata():
    if not META_PATH.exists():
        raise HTTPException(status_code=503, detail="Model metadata is not available yet.")
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@app.post("/predict")
def predict(request: PredictionRequest):
    model = get_model()
    expected = list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else []
    if not expected:
        raise HTTPException(status_code=500, detail="The model does not expose its training feature schema.")
    row = pd.DataFrame([request.features]).reindex(columns=expected)
    for column in expected:
        if column == CHAINAGE:
            row[column] = pd.to_numeric(row[column], errors="coerce")
        else:
            row[column] = row[column].astype(object)
    row = row.where(pd.notna(row), float("nan"))
    prediction = str(model.predict(row)[0])
    response = {
        "predicted_severity_class": prediction,
        "interpretation": "Source class label only; confirm the official codebook before assigning a severity name.",
    }
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(row)[0]
        response["class_probabilities"] = {
            str(label): float(prob) for label, prob in zip(model.classes_, probabilities)
        }
    return response
