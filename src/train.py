from __future__ import annotations
import argparse
import json
from pathlib import Path
from src.data import load_dataset, validate_dataset
from src.modeling import train_models, save_artifacts

def main():
    parser = argparse.ArgumentParser(description="Train Indian highway accident severity models.")
    parser.add_argument("--data", default="data/ETP_4_New_Data_Accidents.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    df = load_dataset(args.data)
    ok, errors = validate_dataset(df)
    if not ok:
        raise SystemExit("\n".join(errors))
    model, evaluation, _, _ = train_models(df, test_size=args.test_size)
    save_artifacts(model, evaluation)
    print(json.dumps(evaluation["metrics"], indent=2))
    print(f"Saved model: artifacts/severity_model.joblib | Best: {evaluation['best_model']}")

if __name__ == "__main__":
    main()
