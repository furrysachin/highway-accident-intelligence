# Indian Highway Accident Intelligence

An end-to-end machine-learning application for **exploratory road-safety analytics and retrospective accident-severity classification** using the Indian highway dataset published on Zenodo.

> **Important safety and scientific limitation:** this project analyses recorded accidents. The source data contains accident records, not continuous pre-crash traffic telemetry. Predictions must not be presented as real-time crash warnings, causal explanations, or proof that an accident can be prevented. Severity labels are shown as source classes (for example, class 2/3/4) until an authoritative label codebook is confirmed.

## Dataset

- Source: [Zenodo record 16946653](https://zenodo.org/records/16946653)
- File: `ETP_4_New_Data_Accidents.csv`
- 8,116 records across four NHAI highway stretches: Pune–Solapur, Barwa-Adda–Panagarh, Chengapally–Walayar and Nagpur.
- License: CC BY 4.0. Cite the dataset creators when reusing the data: Humera Khanum, Anshul Garg, Mir Iqbal Faheem and Rushikesh Kulkarni.
- Dataset is downloaded at runtime; it is not committed to this repository.

The dataset's observed fields include date, weekday, accident time, location code, chainage, roadside code, severity code, cause code, road feature/condition, weather and vehicle types. Categorical code meanings should be taken from the source documentation, not guessed.

## Features

- Streamlit frontend with dataset upload / source download.
- Dataset health checks, missing-value and class-distribution views.
- Highway segment and time-based exploratory analysis.
- Reproducible train/test split with stratification.
- Baseline DummyClassifier, Logistic Regression and Random Forest pipelines.
- Macro-F1, weighted-F1, balanced accuracy, per-class precision/recall and confusion matrix.
- Feature-importance view (permutation importance).
- Interactive single-record severity-class estimate.
- FastAPI endpoints for health, model metadata, and real-world place/route lookup.
- Interactive Next.js map with OpenStreetMap tiles, Nominatim place search and OSRM driving routes.
- Model artifacts stored locally under `artifacts/`.

## Quick start

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app downloads the CSV from Zenodo on first use. You can also upload the CSV manually in the sidebar.

## Train from CLI

```bash
python -m src.train --data data/ETP_4_New_Data_Accidents.csv
```

Training writes:
- `artifacts/severity_model.joblib`
- `artifacts/evaluation.json`

## Start API

Train a model first, then:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

- `GET /health`
- `GET /metadata`
- `POST /predict` (model inference endpoint; not exposed as a manual form in the map UI)
- `GET /map/search?q=Pune` (OpenStreetMap place search)
- `GET /map/route?start_lat=18.52&start_lon=73.85&end_lat=19.07&end_lon=72.88` (driving route geometry, distance, estimated duration, turn-by-turn steps, and nearby official blackspots)

Example request (use the exact feature names and values shown by `GET /metadata`):

```json
{
  "features": {
    "Day_of_Week": 3,
    "Time_of_Accident": "14:30",
    "Accident_Location_A": 2,
    "Accident_Location_A_Chainage_km": 180.5,
    "Accident_Location_A_Chainage_km_RoadSide": 1,
    "Causes_D": 2,
    "Road_Feature_E": 2,
    "Road_Condition_F": 3,
    "Weather_Conditions_H": 8,
    "Vehicle_Type_Involved_J_V1": 1,
    "Vehicle_Type_Involved_J_V2": 0
  }
}
```

The app automatically excludes the target `Accident_Severity_C` from model inputs. Date and time are transformed into calendar/time features; raw date is not used as a predictive feature.

## Automated tests and reproducible training

GitHub Actions workflows are included:

- **Python CI** runs `pytest -q` on pushes to `main`, pull requests and manual dispatch. Tests cover dataset validation, feature engineering, model fitting, metric ranges and artifact serialization.
- **Train on Zenodo dataset** can be started manually from the repository's Actions tab. It also runs monthly, downloads the public dataset, validates it, trains all classifiers and uploads `evaluation.json` plus the trained model as a workflow artifact for 30 days.

The workflow-generated metrics are the real-data evaluation output. No performance score is hard-coded in this README; report the values from the generated `evaluation.json` only.

## Deploy the frontend

The Streamlit app can be deployed using Streamlit Community Cloud:

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Choose **Create app** and select this repository, the `main` branch and `app.py`.
3. Deploy. The app downloads the public Zenodo CSV when it starts.

The FastAPI service is a separate process and requires a trained model artifact for model endpoints. It also provides map endpoints that call OpenStreetMap Nominatim for place search and the public OSRM service for driving routes and turn-by-turn steps. The route response includes nearby georeferenced blackspots transcribed from the Maharashtra Highway Traffic Police 2021–2023 report. The frontend displays these as red markers only when they fall within 5 km of the selected route. Configure the frontend `NEXT_PUBLIC_API_URL` to point to this API. Public geocoding/routing services have usage policies and availability limits; production traffic may require a hosted provider.

**Map data limitation:** the current accident CSV contains location codes and chainage but no verified per-incident GPS coordinates. Therefore, red markers are not individual records from that CSV. They represent official high-accident blackspot locations published by Maharashtra Highway Traffic Police for 2021–2023, with source coordinates and reported accident/fatality totals. They are historical blackspots, not live crash alerts and not a complete list of every accident. Source report: [Maharashtra Black Spot Report 2021–2023 (PDF)](https://cdnbbsr.s3waas.gov.in/s35dec707028b05bcbd3a1db5640f842c5/uploads/2025/01/202501241645153799.pdf).

## Methodology and validation

- The target is `Accident_Severity_C`.
- The task is multiclass classification, not regression.
- Categorical code columns are treated as categorical; chainage is numeric.
- Models use a stratified holdout split and preprocessing fitted only on training data.
- Macro-F1 and per-class recall are emphasized because class imbalance can make accuracy misleading.
- This dataset contains only 8,116 accident records from four selected highway projects. Results may not generalize to other roads, years or operating conditions.
- Retrospective severity classification is not the same as pre-accident risk prediction. Do not deploy as an emergency-response or road-control system.

## Project structure

```
.
├── app.py                 # Streamlit frontend
├── src/
│   ├── __init__.py
│   ├── data.py             # Source download and validation
│   ├── modeling.py         # Preprocessing, training, evaluation
│   ├── train.py            # CLI training entry point
│   └── api.py              # FastAPI inference API
├── tests/
│   ├── test_data.py
│   └── test_modeling.py
├── .github/workflows/
│   ├── ci.yml              # Automated test suite
│   └── train.yml           # Scheduled/manual model training
├── data/                   # downloaded CSV (gitignored)
├── artifacts/              # trained model and metadata (gitignored)
├── requirements.txt
└── .gitignore
```

## Attribution

Dataset: [Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models](https://doi.org/10.5281/zenodo.16946653), Zenodo, CC BY 4.0. Please retain attribution to the dataset creators and review the dataset record for updates and full context.

## Disclaimer

This is an educational portfolio project. It is not an officially validated road-safety product and must not be used to make operational safety decisions.
