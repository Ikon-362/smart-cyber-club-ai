import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Smart Cyber Club AI", version="0.1.0")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "machine_learning" / "artifacts" / "occupancy_xgboost.joblib"
METRICS_PATH = PROJECT_ROOT / "machine_learning" / "artifacts" / "metrics.json"
FRONTEND_PATH = PROJECT_ROOT / "frontend" / "public"
sys.path.insert(0, str(PROJECT_ROOT / "machine_learning" / "src"))

from smart_cyber_ml.data import FEATURE_COLUMNS, generate_synthetic_occupancy, write_synthetic_data
from smart_cyber_ml.model import metrics_as_dict, train_and_evaluate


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


@app.get("/model/status")
def model_status() -> dict[str, object]:
    if not MODEL_PATH.exists():
        return {"trained": False, "metrics": None}
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
    return {"trained": True, "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)), "metrics": metrics}


@app.post("/model/train")
def train_model() -> dict[str, object]:
    write_synthetic_data(PROJECT_ROOT / "machine_learning" / "data" / "generated")
    metrics = train_and_evaluate(generate_synthetic_occupancy(), MODEL_PATH)
    payload = metrics_as_dict(metrics)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"trained": True, "data_origin": "synthetic_demo", "metrics": payload}


@app.post("/forecast")
def forecast(payload: ForecastRequest) -> dict[str, float]:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model is not trained. Run machine_learning/scripts/train.py")
    model = joblib.load(MODEL_PATH)
    features = pd.DataFrame([payload.model_dump()])
    predicted_rate = float(model.predict(features)[0])
    return {"predicted_occupancy_rate": max(0.0, min(1.0, predicted_rate))}


@app.post("/model/predict/csv")
async def predict_csv(file: UploadFile = File(...)) -> dict[str, object]:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model is not trained. Train the model first.")
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file.")
    try:
        data = pd.read_csv(file.file)
    except Exception as error:
        raise HTTPException(status_code=400, detail="Unable to read CSV file.") from error
    missing_columns = sorted(set(FEATURE_COLUMNS).difference(data.columns))
    if missing_columns:
        raise HTTPException(status_code=400, detail=f"CSV is missing: {', '.join(missing_columns)}")
    predictions = joblib.load(MODEL_PATH).predict(data[FEATURE_COLUMNS])
    data["predicted_occupancy_rate"] = predictions.clip(0, 1)
    data["predicted_occupied_pcs"] = (data["predicted_occupancy_rate"] * data["active_stations"]).round().astype(int)
    return {"rows": data.to_dict(orient="records"), "count": len(data)}


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(FRONTEND_PATH / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_PATH), name="static")
