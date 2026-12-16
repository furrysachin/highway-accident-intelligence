from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Accident_Severity_C"
DROP_COLUMNS = {"Date", "Time_of_Accident", TARGET}

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    from src.data import prepare_dataframe
    work = prepare_dataframe(df)
    X = work.drop(columns=[c for c in DROP_COLUMNS if c in work.columns], errors="ignore")
    # Numeric codes are categorical labels, not continuous measurements.
    categorical = [c for c in X.columns if c != "Accident_Location_A_Chainage_km"]
    for col in categorical:
        # Use plain object dtype with numpy NaN; pandas StringDtype uses pd.NA,
        # which older sklearn SimpleImputer versions cannot safely evaluate.
        X[col] = X[col].astype(object)
    X = X.where(pd.notna(X), np.nan)
    if "Accident_Location_A_Chainage_km" in X:
        X["Accident_Location_A_Chainage_km"] = pd.to_numeric(
            X["Accident_Location_A_Chainage_km"], errors="coerce"
        )
    return X

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = [c for c in X.columns if c != "Accident_Location_A_Chainage_km"]
    numeric = [c for c in X.columns if c not in categorical]
    transformers = []
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    if numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("numeric", num_pipe, numeric))
    return ColumnTransformer(transformers=transformers, remainder="drop")

def train_models(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    if TARGET not in df:
        raise ValueError(f"Dataset must contain target column {TARGET!r}")
    clean = df.dropna(subset=[TARGET]).copy()
    y = clean[TARGET].astype(str)
    X = build_features(clean)
    if y.nunique() < 2:
        raise ValueError("At least two severity classes are required.")
    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError("Each target class needs at least two rows for stratified splitting.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    models = {
        "Dummy baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=2, class_weight="balanced_subsample",
            random_state=random_state, n_jobs=-1
        ),
    }
    results, fitted = [], {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", build_preprocessor(X_train)), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append({
            "model": name,
            "accuracy": float(accuracy_score(y_test, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
            "macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        })
        fitted[name] = {"pipeline": pipe, "predictions": pred}
    best_name = max(results, key=lambda row: row["macro_f1"])["model"]
    best = fitted[best_name]["pipeline"]
    pred = fitted[best_name]["predictions"]
    labels = sorted(y.unique())
    report = classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0)
    evaluation = {
        "best_model": best_name,
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "classification_report": report,
        "metrics": results,
        "test_rows": int(len(y_test)),
        "train_rows": int(len(y_train)),
        "feature_columns": list(X.columns),
    }
    return best, evaluation, X_test, y_test

def save_artifacts(model, evaluation: dict, directory: str | Path = "artifacts") -> None:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path / "severity_model.joblib")
    (path / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
