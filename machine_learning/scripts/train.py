import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "machine_learning" / "src"))

from smart_cyber_ml.data import generate_synthetic_occupancy, write_synthetic_data
from smart_cyber_ml.model import metrics_as_dict, train_and_evaluate


def main() -> None:
    artifacts_dir = PROJECT_ROOT / "machine_learning" / "artifacts"
    write_synthetic_data(PROJECT_ROOT / "machine_learning" / "data" / "generated")
    metrics = train_and_evaluate(generate_synthetic_occupancy(), artifacts_dir / "occupancy_xgboost.joblib")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics_as_dict(metrics), indent=2), encoding="utf-8")
    print(json.dumps(metrics_as_dict(metrics), indent=2))


if __name__ == "__main__":
    main()
