from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["hour", "day_of_week", "is_weekend", "is_holiday", "active_stations", "rolling_occupancy"]
TARGET_COLUMN = "occupancy_rate"


def generate_synthetic_occupancy(rows: int = 2_000, seed: int = 42) -> pd.DataFrame:
    """Create explicitly synthetic occupancy observations for pipeline demonstration."""
    random = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="h", tz="UTC")
    hour = timestamps.hour.to_numpy()
    day_of_week = timestamps.dayofweek.to_numpy()
    is_weekend = (day_of_week >= 5).astype(int)
    is_holiday = random.binomial(1, 0.04, rows)
    active_stations = random.integers(45, 61, rows)
    evening_demand = np.exp(-((hour - 19) ** 2) / 20)
    rolling_occupancy = np.clip(0.18 + 0.35 * evening_demand + 0.14 * is_weekend + random.normal(0, 0.07, rows), 0, 1)
    occupancy_rate = np.clip(
        0.08 + 0.44 * evening_demand + 0.16 * is_weekend + 0.06 * is_holiday + 0.20 * rolling_occupancy + random.normal(0, 0.06, rows),
        0,
        1,
    )
    return pd.DataFrame({
        "timestamp": timestamps,
        "hour": hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "active_stations": active_stations,
        "rolling_occupancy": rolling_occupancy,
        TARGET_COLUMN: occupancy_rate,
        "data_origin": "synthetic_demo",
    })


def write_synthetic_data(output_dir: str | Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = generate_synthetic_occupancy()
    training_path = output_dir / "synthetic_occupancy.csv"
    inference_path = output_dir / "sample_inference.csv"
    data.to_csv(training_path, index=False)
    data.sample(10, random_state=42)[FEATURE_COLUMNS].to_csv(inference_path, index=False)
    return training_path, inference_path
