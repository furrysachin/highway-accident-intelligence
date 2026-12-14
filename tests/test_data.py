import pandas as pd
from src.data import validate_dataset, prepare_dataframe
from src.modeling import build_features

def sample():
    return pd.DataFrame({
        "Date": ["01/01/2020", "02/01/2020", "03/01/2020", "04/01/2020", "05/01/2020", "06/01/2020"],
        "Day_of_Week": [1,2,3,4,5,6],
        "Time_of_Accident": ["10:00","11:30","12:00","13:00","14:00","15:00"],
        "Accident_Location_A": [1,1,2,2,3,3],
        "Accident_Location_A_Chainage_km": [1.1,1.2,2.1,2.2,3.1,3.2],
        "Accident_Location_A_Chainage_km_RoadSide": [1,2,1,2,1,2],
        "Accident_Severity_C": [2,3,2,3,4,4],
        "Causes_D": [1,2,1,2,1,2],
        "Road_Feature_E": [1,1,2,2,3,3],
        "Road_Condition_F": [1,2,1,2,1,2],
        "Weather_Conditions_H": [1,1,2,2,3,3],
        "Vehicle_Type_Involved_J_V1": [1,2,1,2,1,2],
        "Vehicle_Type_Involved_J_V2": [0,0,1,1,0,1],
    })

def test_validate_dataset():
    ok, errors = validate_dataset(sample())
    assert ok
    assert errors == []

def test_prepare_calendar_features():
    out = prepare_dataframe(sample())
    assert "Accident_Hour" in out
    assert "Accident_Month" in out

def test_target_not_in_features():
    X = build_features(sample())
    assert "Accident_Severity_C" not in X.columns
