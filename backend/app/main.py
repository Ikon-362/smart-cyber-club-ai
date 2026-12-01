from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Smart Cyber Club AI", version="0.1.0")
MODEL_PATH = Path(__file__).resolve().parents[2] / "machine_learning" / "artifacts" / "occupancy_xgboost.joblib"


class ForecastRequest(BaseModel):
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)
    is_holiday: int = Field(ge=0, le=1)
    active_stations: int = Field(gt=0)
    rolling_occupancy: float = Field(ge=0, le=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/forecast")
def forecast(payload: ForecastRequest) -> dict[str, float]:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model is not trained. Run machine_learning/scripts/train.py")
    model = joblib.load(MODEL_PATH)
    features = pd.DataFrame([payload.model_dump()])
    predicted_rate = float(model.predict(features)[0])
    return {"predicted_occupancy_rate": max(0.0, min(1.0, predicted_rate))}
