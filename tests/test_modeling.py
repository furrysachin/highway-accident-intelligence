import json
import pandas as pd
import joblib

from src.modeling import TARGET, train_models, save_artifacts


def make_dataset(rows_per_class=24):
    rows = []
    for label in (2, 3, 4):
        for i in range(rows_per_class):
            rows.append({
                "Date": f"{(i % 28) + 1:02d}/01/2022",
                "Day_of_Week": (i % 7) + 1,
                "Time_of_Accident": f"{8 + (i % 10):02d}:15",
                "Accident_Location_A": (i % 4) + 1,
                "Accident_Location_A_Chainage_km": float(i * 2 + label),
                "Accident_Location_A_Chainage_km_RoadSide": (i % 2) + 1,
                TARGET: label,
                "Causes_D": (i % 5) + 1,
                "Road_Feature_E": (i % 3) + 1,
                "Road_Condition_F": (i % 4) + 1,
                "Weather_Conditions_H": (i % 6) + 1,
                "Vehicle_Type_Involved_J_V1": (i % 5) + 1,
                "Vehicle_Type_Involved_J_V2": (i % 4),
            })
    return pd.DataFrame(rows)


def test_train_models_returns_valid_metrics():
    model, evaluation, X_test, y_test = train_models(make_dataset(), test_size=0.25)
    assert evaluation["best_model"] in {"Dummy baseline", "Logistic Regression", "Random Forest"}
    assert len(X_test) == len(y_test)
    assert evaluation["test_rows"] == len(y_test)
    assert evaluation["train_rows"] + evaluation["test_rows"] == len(make_dataset())
    assert len(evaluation["metrics"]) == 3
    for row in evaluation["metrics"]:
        assert 0.0 <= row["macro_f1"] <= 1.0
        assert 0.0 <= row["balanced_accuracy"] <= 1.0
    assert TARGET not in model.feature_names_in_


def test_save_artifacts_writes_model_and_metrics(tmp_path):
    model, evaluation, _, _ = train_models(make_dataset(rows_per_class=8))
    save_artifacts(model, evaluation, tmp_path)
    assert (tmp_path / "severity_model.joblib").is_file()
    assert (tmp_path / "evaluation.json").is_file()
    assert joblib.load(tmp_path / "severity_model.joblib") is not None
    saved = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    assert saved["best_model"] == evaluation["best_model"]
