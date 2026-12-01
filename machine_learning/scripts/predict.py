import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "machine_learning" / "src"))

from smart_cyber_ml.data import FEATURE_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict PC occupancy rate from CSV features.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "machine_learning" / "artifacts" / "predictions.csv")
    arguments = parser.parse_args()
    model_path = PROJECT_ROOT / "machine_learning" / "artifacts" / "occupancy_xgboost.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run train.py first.")
    data = pd.read_csv(arguments.input)
    missing = set(FEATURE_COLUMNS).difference(data.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {', '.join(sorted(missing))}")
    data["predicted_occupancy_rate"] = model = joblib.load(model_path).predict(data[FEATURE_COLUMNS])
    data["predicted_occupied_pcs"] = (data["predicted_occupancy_rate"] * data["active_stations"]).round().astype(int)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(arguments.output, index=False)
    print(f"Predictions saved to {arguments.output}")


if __name__ == "__main__":
    main()
