from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from .data import FEATURE_COLUMNS, TARGET_COLUMN


@dataclass(frozen=True)
class EvaluationMetrics:
    mae: float
    rmse: float
    r2: float


def train_and_evaluate(data: pd.DataFrame, model_path: str | Path) -> EvaluationMetrics:
    train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)
    model = XGBRegressor(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
    )
    model.fit(train_data[FEATURE_COLUMNS], train_data[TARGET_COLUMN])
    predictions = model.predict(test_data[FEATURE_COLUMNS])
    metrics = EvaluationMetrics(
        mae=float(mean_absolute_error(test_data[TARGET_COLUMN], predictions)),
        rmse=float(mean_squared_error(test_data[TARGET_COLUMN], predictions) ** 0.5),
        r2=float(r2_score(test_data[TARGET_COLUMN], predictions)),
    )
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return metrics


def metrics_as_dict(metrics: EvaluationMetrics) -> dict[str, float]:
    return asdict(metrics)
