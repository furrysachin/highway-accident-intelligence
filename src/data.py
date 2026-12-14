from __future__ import annotations

from pathlib import Path
from typing import Tuple
import pandas as pd
import requests

DATA_URL = "https://zenodo.org/records/16946653/files/ETP_4_New_Data_Accidents.csv?download=1"
EXPECTED_TARGET = "Accident_Severity_C"
EXPECTED_COLUMNS = [
    "Date", "Day_of_Week", "Time_of_Accident", "Accident_Location_A",
    "Accident_Location_A_Chainage_km", "Accident_Location_A_Chainage_km_RoadSide",
    "Accident_Severity_C", "Causes_D", "Road_Feature_E", "Road_Condition_F",
    "Weather_Conditions_H", "Vehicle_Type_Involved_J_V1", "Vehicle_Type_Involved_J_V2",
]

def load_dataset(path: str | Path = "data/ETP_4_New_Data_Accidents.csv") -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(DATA_URL, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return pd.read_csv(path)

def validate_dataset(df: pd.DataFrame) -> Tuple[bool, list[str]]:
    errors: list[str] = []
    if df.empty:
        errors.append("The CSV contains no rows.")
    if EXPECTED_TARGET not in df.columns:
        errors.append(f"Required target column '{EXPECTED_TARGET}' is missing.")
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        errors.append("Expected dataset columns missing: " + ", ".join(missing))
    if EXPECTED_TARGET in df.columns and df[EXPECTED_TARGET].nunique(dropna=True) < 2:
        errors.append("At least two target classes are required for classification.")
    return not errors, errors

def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    if "Date" in out:
        dates = pd.to_datetime(out["Date"], dayfirst=True, errors="coerce")
        out["Accident_Month"] = dates.dt.month
        out["Accident_Year"] = dates.dt.year
    if "Time_of_Accident" in out:
        times = pd.to_datetime(out["Time_of_Accident"].astype(str), format="%H:%M", errors="coerce")
        out["Accident_Hour"] = times.dt.hour
        out["Accident_Minute"] = times.dt.minute
    return out
