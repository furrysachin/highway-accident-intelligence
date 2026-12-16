from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import requests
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


@app.get("/map/search")
def map_search(q: str):
    """Search a real-world place using OpenStreetMap Nominatim."""
    query = q.strip()
    if len(query) < 3 or len(query) > 120:
        raise HTTPException(status_code=400, detail="Search must be between 3 and 120 characters.")
    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "jsonv2", "limit": 5, "addressdetails": 1},
            headers={"User-Agent": "Roadwise-Highway-Accident-Intelligence/1.0 (educational mapping project)"},
            timeout=12,
        )
        response.raise_for_status()
        places = response.json()
        return [
            {
                "name": place.get("display_name", ""),
                "lat": float(place["lat"]),
                "lon": float(place["lon"]),
                "type": place.get("type", ""),
            }
            for place in places
            if "lat" in place and "lon" in place
        ]
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Location search is temporarily unavailable.") from exc


@app.get("/map/route")
def map_route(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
):
    """Return a drivable route from the public OSRM routing service."""
    coords = (start_lat, start_lon, end_lat, end_lon)
    if not all(-180 <= value <= 180 for value in coords):
        raise HTTPException(status_code=400, detail="Coordinates are outside valid bounds.")
    if not (-90 <= start_lat <= 90 and -90 <= end_lat <= 90):
        raise HTTPException(status_code=400, detail="Latitude must be between -90 and 90.")
    try:
        url = (
            "https://router.project-osrm.org/route/v1/driving/"
            f"{start_lon},{start_lat};{end_lon},{end_lat}"
        )
        response = requests.get(
            url,
            params={"overview": "full", "geometries": "geojson", "steps": "false"},
            headers={"User-Agent": "Roadwise-Highway-Accident-Intelligence/1.0"},
            timeout=25,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != "Ok" or not payload.get("routes"):
            raise HTTPException(status_code=404, detail="No drivable route was found between these places.")
        route = payload["routes"][0]
        return {
            "geometry": route["geometry"],
            "distance_km": round(route["distance"] / 1000, 1),
            "duration_min": round(route["duration"] / 60),
            "source": "OpenStreetMap roads via OSRM",
        }
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Route service is temporarily unavailable.") from exc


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
