from __future__ import annotations
import json
import math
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

# Official Maharashtra Highway Traffic Police blackspots (2021-2023).
# Coordinates and counts transcribed from the state blackspot report.
MAHARASHTRA_BLACKSPOTS = [
    {"name": "Shinde Petrol Pump", "area": "Dehu Road, Pimpri-Chinchwad", "road": "NH-48", "lat": 18.667885, "lon": 73.727253, "accidents": 13, "fatalities": 10},
    {"name": "Punawale Bridge", "area": "Hinjawadi, Pimpri-Chinchwad", "road": "NH-48", "lat": 18.644608, "lon": 73.736746, "accidents": 10, "fatalities": 9},
    {"name": "Wakad Naka / Bhujbal Chowk", "area": "Hinjawadi, Pimpri-Chinchwad", "road": "NH-48", "lat": 18.594193, "lon": 73.730166, "accidents": 21, "fatalities": 10},
    {"name": "Chandani Chowk", "area": "Pune", "road": "NH-48", "lat": 18.507304, "lon": 73.782751, "accidents": 8, "fatalities": 3},
    {"name": "Audi Showroom", "area": "Hinjawadi, Pimpri-Chinchwad", "road": "NH-48", "lat": 18.54795, "lon": 73.773158, "accidents": 7, "fatalities": 4},
    {"name": "Rangala Panjab Hotel", "area": "Hinjawadi, Pimpri-Chinchwad", "road": "NH-48", "lat": 18.542772, "lon": 73.7776651, "accidents": 5, "fatalities": 4},
    {"name": "Sutarwadi Bridge", "area": "Hinjawadi, Pimpri-Chinchwad", "road": "NH-48", "lat": 18.536831, "lon": 73.781259, "accidents": 14, "fatalities": 8},
    {"name": "Old Mumbai Pune Highway, Kolkhe", "area": "Panvel, Navi Mumbai", "road": "NH-4", "lat": 18.96516, "lon": 73.14013, "accidents": 11, "fatalities": 6},
    {"name": "Shivshambho Naka Signal", "area": "Panvel, Navi Mumbai", "road": "NH-4", "lat": 18.97911, "lon": 73.11634, "accidents": 6, "fatalities": 4},
    {"name": "Khidukpada, Mumbra to Panvel", "area": "Kalamboli, Navi Mumbai", "road": "NH-4", "lat": 19.0398461, "lon": 73.1050985, "accidents": 7, "fatalities": 2},
    {"name": "Navale Bridge", "area": "Sinhgad Road, Pune", "road": "NH-04", "lat": 18.452798, "lon": 73.828639, "accidents": 22, "fatalities": 13},
    {"name": "Selfy Point, Narhe", "area": "Pune", "road": "NH-04", "lat": 18.452798, "lon": 73.8286639, "accidents": 14, "fatalities": 8},
    {"name": "Katraj Chowk", "area": "Pune", "road": "NH-04", "lat": 18.44825, "lon": 73.85854, "accidents": 6, "fatalities": 2},
    {"name": "Dari Pool", "area": "Pune", "road": "NH-04", "lat": 18.433057, "lon": 73.838033, "accidents": 18, "fatalities": 18},
    {"name": "Katraj New Tunnel", "area": "Pune", "road": "NH-04", "lat": 18.433196, "lon": 73.838035, "accidents": 12, "fatalities": 10},
    {"name": "Mai Mangeshkar Hospital", "area": "Warje, Pune", "road": "NH-04", "lat": 18.48519, "lon": 73.79975, "accidents": 10, "fatalities": 5},
    {"name": "Mutha River Bridge", "area": "Warje, Pune", "road": "NH-04", "lat": 18.48329, "lon": 73.8011, "accidents": 7, "fatalities": 5},
    {"name": "Dukkar Khind", "area": "Warje, Pune", "road": "NH-04", "lat": 18.57773, "lon": 73.76489, "accidents": 9, "fatalities": 5},
]

def distance_to_route_m(point_lat: float, point_lon: float, coordinates: list) -> float:
    """Approximate shortest point-to-polyline distance in metres."""
    best = float("inf")
    for (lon1, lat1), (lon2, lat2) in zip(coordinates, coordinates[1:]):
        mean_lat = math.radians((lat1 + lat2 + point_lat) / 3)
        scale_x = 111320 * math.cos(mean_lat)
        scale_y = 110540
        ax, ay = (lon1 - point_lon) * scale_x, (lat1 - point_lat) * scale_y
        bx, by = (lon2 - point_lon) * scale_x, (lat2 - point_lat) * scale_y
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        t = 0 if denom == 0 else max(0, min(1, -(ax * dx + ay * dy) / denom))
        best = min(best, math.hypot(ax + t * dx, ay + t * dy))
    return best

def format_route_instruction(maneuver: dict, road: str) -> str:
    kind = maneuver.get("type", "continue").replace("_", " ")
    modifier = maneuver.get("modifier", "")
    road_text = road or "the road"
    if kind == "depart":
        return f"Start on {road_text}"
    if kind == "arrive":
        return "You have arrived at your destination"
    if kind in {"turn", "new name", "continue", "merge", "fork", "on ramp", "off ramp", "end of road", "roundabout", "rotary", "exit roundabout"}:
        action = f"{kind} {modifier}".strip()
        return f"{action.capitalize()} onto {road_text}"
    return f"Continue on {road_text}"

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



# Official MoRTH Road Accidents in India 2024 report (Tables 5.1 and 6.2).
# City-level totals are published for 50 million-plus cities only.
INDIA_ACCIDENTS_2024 = {
"andhra pradesh":19557,"arunachal pradesh":277,"assam":7848,"bihar":11610,"chhattisgarh":14857,"goa":2682,"gujarat":15588,"haryana":9806,"himachal pradesh":2156,"jharkhand":5196,"karnataka":43062,"kerala":48834,"madhya pradesh":56669,"maharashtra":36118,"manipur":299,"meghalaya":269,"mizoram":118,"nagaland":129,"odisha":12375,"punjab":6063,"rajasthan":24838,"sikkim":149,"tamil nadu":67526,"telangana":25986,"tripura":578,"uttarakhand":1747,"uttar pradesh":46052,"west bengal":13702,"andaman and nicobar islands":135,"chandigarh":169,"dadra and nagar haveli and daman and diu":152,"delhi":5657,"jammu and kashmir":5808,"ladakh":264,"lakshadweep":0,"puducherry":1431}
CITY_ACCIDENTS_2024 = {
"agra":1223,"ahmedabad":1586,"allahabad":1246,"prayagraj":1246,"amritsar":111,"asansol":480,"durgapur":480,"aurangabad":582,"chhatrapati sambhajinagar":582,"bengaluru":4769,"bangalore":4769,"bhopal":2900,"chandigarh":169,"chennai":3762,"coimbatore":1176,"delhi":5657,"dhanbad":349,"faridabad":592,"ghaziabad":996,"gwalior":2040,"hyderabad":3785,"indore":3488,"jabalpur":3928,"jaipur":3115,"jamshedpur":348,"jodhpur":750,"kannur":1718,"kanpur":1448,"kozhikode":2357,"calicut":2357,"kochi":3167,"cochin":3167,"kolkata":1942,"kollam":1984,"kota":491,"lucknow":1630,"ludhiana":477,"madurai":645,"malappuram":3483,"mallapuram":3483,"meerut":911,"mumbai":2604,"bombay":2604,"nagpur":1255,"nashik":512,"nasik":512,"patna":466,"pune":1403,"raipur":2079,"rajkot":416,"srinagar":441,"surat":659,"thiruvananthapuram":2292,"trivandrum":2292,"thrissur":2411,"trichur":2411,"tiruchirappalli":563,"trichy":563,"vadodara":557,"baroda":557,"varanasi":538,"banaras":538,"vijayawada":1343,"visakhapatnam":1283,"vizag":1283}
STATE_ALIASES = {"orissa":"odisha","nct of delhi":"delhi","national capital territory of delhi":"delhi","jammu kashmir":"jammu and kashmir","andaman nicobar islands":"andaman and nicobar islands","dadra and nagar haveli":"dadra and nagar haveli and daman and diu","daman and diu":"dadra and nagar haveli and daman and diu"}

def normalize_place_name(value: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in value).split())

@app.get("/map/accidents")
def map_accidents(q: str):
    """Return official 2024 city totals where published, otherwise State/UT totals."""
    query = q.strip()
    if len(query) < 3 or len(query) > 120:
        raise HTTPException(status_code=400, detail="Search must be between 3 and 120 characters.")
    try:
        response = requests.get("https://nominatim.openstreetmap.org/search",
            params={"q":query,"format":"jsonv2","limit":1,"addressdetails":1,"countrycodes":"in"},
            headers={"User-Agent":"Roadwise-Highway-Accident-Intelligence/1.0 (educational mapping project)"},timeout=12)
        response.raise_for_status()
        places=response.json()
        if not places:
            raise HTTPException(status_code=404,detail="No matching Indian location was found.")
        place=places[0]; address=place.get("address",{})
        candidates=[normalize_place_name(address.get(k,"")) for k in ("city","town","municipality","city_district") if address.get(k)]
        candidates.append(normalize_place_name(query))
        city_key=next((v for v in candidates if v in CITY_ACCIDENTS_2024),None)
        if city_key:
            return {"searched_location":place.get("display_name",query),"matched_location":city_key.title(),"accidents":CITY_ACCIDENTS_2024[city_key],"year":2024,"geographic_level":"million_plus_city","data_source":"MoRTH, Road Accidents in India 2024, Table 6.2","note":"Official city total for one of India's 50 million-plus cities. Not a neighbourhood, district, road-segment or live count."}
        state=(address.get("state") or address.get("state_district") or "").strip()
        state_key=STATE_ALIASES.get(normalize_place_name(state),normalize_place_name(state))
        if state_key not in INDIA_ACCIDENTS_2024:
            raise HTTPException(status_code=404,detail="Could not match this place to an official State/UT accident total.")
        return {"searched_location":place.get("display_name",query),"matched_location":state,"accidents":INDIA_ACCIDENTS_2024[state_key],"year":2024,"geographic_level":"state_or_ut","data_source":"MoRTH, Road Accidents in India 2024, Table 5.1","note":"State/UT total only, not a city, district, neighbourhood or road-specific count. MoRTH's 2024 report publishes city totals for 50 million-plus cities; it does not provide district-wise totals."}
    except requests.RequestException as exc:
        raise HTTPException(status_code=502,detail="Location lookup is temporarily unavailable.") from exc

@app.get("/map/route")
def map_route(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
):
    """Return driving geometry, turn-by-turn steps and nearby official blackspots."""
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
            params={"overview": "full", "geometries": "geojson", "steps": "true"},
            headers={"User-Agent": "Roadwise-Highway-Accident-Intelligence/1.0"},
            timeout=25,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != "Ok" or not payload.get("routes"):
            raise HTTPException(status_code=404, detail="No drivable route was found between these places.")
        route = payload["routes"][0]
        geometry = route["geometry"]
        route_coords = geometry.get("coordinates", [])
        steps = []
        for leg in route.get("legs", []):
            for step in leg.get("steps", []):
                maneuver = step.get("maneuver", {})
                road = step.get("name") or step.get("ref") or "unnamed road"
                steps.append({
                    "instruction": format_route_instruction(maneuver, road),
                    "road": road,
                    "distance_m": round(step.get("distance", 0)),
                    "duration_min": round(step.get("duration", 0) / 60, 1),
                    "type": maneuver.get("type", "continue"),
                    "modifier": maneuver.get("modifier", ""),
                })
        nearby_blackspots = []
        for spot in MAHARASHTRA_BLACKSPOTS:
            distance_m = distance_to_route_m(spot["lat"], spot["lon"], route_coords)
            if distance_m <= 5000:
                nearby_blackspots.append({**spot, "distance_from_route_km": round(distance_m / 1000, 2)})
        return {
            "geometry": geometry,
            "distance_km": round(route["distance"] / 1000, 1),
            "duration_min": round(route["duration"] / 60),
            "source": "OpenStreetMap roads via OSRM",
            "steps": steps,
            "blackspots": nearby_blackspots,
            "blackspot_source": "Maharashtra Highway Traffic Police, Black Spots 2021-2023",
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
