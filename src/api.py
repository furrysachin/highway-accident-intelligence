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



# Official MoRTH Road Accidents in India 2025 report: State/UT totals and 50 million-plus cities.
INDIA_ACCIDENTS_2025 = {
    "andhra pradesh": 19374, "arunachal pradesh": 254, "assam": 7981,
    "bihar": 12615, "chhattisgarh": 15470, "goa": 2370, "gujarat": 16204,
    "haryana": 10352, "himachal pradesh": 1932, "jharkhand": 5708,
    "karnataka": 43141, "kerala": 49888, "madhya pradesh": 58183,
    "maharashtra": 36766, "manipur": 321, "meghalaya": 280, "mizoram": 111,
    "nagaland": 111, "odisha": 12782, "punjab": 6281, "rajasthan": 23820,
    "sikkim": 144, "tamil nadu": 71221, "telangana": 27236, "tripura": 527,
    "uttarakhand": 1673, "uttar pradesh": 50769, "west bengal": 15131,
    "andaman and nicobar islands": 180, "chandigarh": 191,
    "dadra and nagar haveli and daman and diu": 153, "delhi": 5689,
    "jammu and kashmir": 5321, "ladakh": 369, "lakshadweep": 4,
    "puducherry": 1393,
}
CITY_ACCIDENTS_2025 = {
    "agra": 1456, "ahmedabad": 1706, "prayagraj": 1477, "allahabad": 1477,
    "amritsar": 127, "asansol": 471, "durgapur": 471, "aurangabad": 645,
    "bengaluru": 5459, "bangalore": 5459, "bhopal": 2867, "chandigarh": 191,
    "chennai": 4116, "coimbatore": 1196, "delhi": 5689, "dhanbad": 387,
    "faridabad": 616, "ghaziabad": 1097, "gwalior": 1951, "hyderabad": 3367,
    "indore": 3502, "jabalpur": 3372, "jaipur": 2859, "jamshedpur": 308,
    "jodhpur": 660, "kannur": 1709, "kanpur": 1458, "kochi": 3192,
    "kolkata": 1987, "kollam": 1972, "kota": 375, "kozhikode": 2347,
    "calicut": 2347, "lucknow": 1714, "ludhiana": 498, "madurai": 647,
    "malappuram": 3566, "meerut": 1019, "mumbai": 2647, "bombay": 2647,
    "nagpur": 1173, "nashik": 518, "nasik": 518, "patna": 467,
    "pune": 1391, "raipur": 2086, "rajkot": 434, "srinagar": 408,
    "surat": 715, "thiruvananthapuram": 2500, "trivandrum": 2500,
    "thrissur": 2656, "trichur": 2656, "tiruchirappalli": 581,
    "trichy": 581, "vadodara": 568, "baroda": 568, "varanasi": 696,
    "banaras": 696, "vijayawada": 1105, "visakhapatnam": 1267,
    "vizag": 1267,
}
STATE_ALIASES = {
    "orissa": "odisha", "nct of delhi": "delhi", "national capital territory of delhi": "delhi",
    "jammu & kashmir": "jammu and kashmir", "andaman & nicobar islands": "andaman and nicobar islands",
    "dadra and nagar haveli": "dadra and nagar haveli and daman and diu",
    "daman and diu": "dadra and nagar haveli and daman and diu",
}

def normalize_place_name(value: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in value).split())

@app.get("/map/accidents")
def map_accidents(q: str):
    """Return official 2025 city total where published; otherwise matched State/UT total."""
    query = q.strip()
    if len(query) < 3 or len(query) > 120:
        raise HTTPException(status_code=400, detail="Search must be between 3 and 120 characters.")
    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "jsonv2", "limit": 1, "addressdetails": 1, "countrycodes": "in"},
            headers={"User-Agent": "Roadwise-Highway-Accident-Intelligence/1.0 (educational mapping project)"},
            timeout=12,
        )
        response.raise_for_status()
        places = response.json()
        if not places:
            raise HTTPException(status_code=404, detail="No matching Indian location was found.")
        place = places[0]
        address = place.get("address", {})
        query_key = normalize_place_name(query)
        city_candidates = [
            normalize_place_name(address.get(key, ""))
            for key in ("city", "town", "municipality", "city_district")
            if address.get(key)
        ]
        city_candidates.append(query_key)
        city_key = next((candidate for candidate in city_candidates if candidate in CITY_ACCIDENTS_2025), None)
        if city_key:
            city_label = city_key.title()
            return {
                "searched_location": place.get("display_name", query),
                "matched_location": city_label,
                "accidents": CITY_ACCIDENTS_2025[city_key],
                "year": 2025,
                "geographic_level": "million_plus_city",
                "data_source": "Ministry of Road Transport and Highways, Road Accidents in India 2025, Table 6.2",
                "note": "This is the official reported total for the named million-plus city. It is not a neighbourhood, road-segment or live accident count.",
            }
        state = (address.get("state") or address.get("state_district") or "").strip()
        state_key = STATE_ALIASES.get(normalize_place_name(state), normalize_place_name(state))
        if state_key not in INDIA_ACCIDENTS_2025:
            raise HTTPException(status_code=404, detail="Official 2025 accident totals are not available for the matched location.")
        return {
            "searched_location": place.get("display_name", query),
            "matched_location": state,
            "accidents": INDIA_ACCIDENTS_2025[state_key],
            "year": 2025,
            "geographic_level": "state_or_ut",
            "data_source": "Ministry of Road Transport and Highways, Road Accidents in India 2025, Table 5.1",
            "note": "This is the total for the matched State/UT, not a city, district, neighbourhood or road-specific count. City-level official totals are published for 50 million-plus cities.",
        }
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Location lookup is temporarily unavailable.") from exc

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
