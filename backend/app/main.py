import json
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Smart Cyber Club AI", version="0.1.0")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "machine_learning" / "artifacts" / "occupancy_xgboost.joblib"
METRICS_PATH = PROJECT_ROOT / "machine_learning" / "artifacts" / "metrics.json"
FRONTEND_PATH = PROJECT_ROOT / "frontend" / "public"
sys.path.insert(0, str(PROJECT_ROOT / "machine_learning" / "src"))

from smart_cyber_ml.data import FEATURE_COLUMNS, generate_synthetic_occupancy, write_synthetic_data
from smart_cyber_ml.model import metrics_as_dict, train_and_evaluate
from integration.senet.csv_adapter import load_sessions, summarize_sessions
from computer_vision.analyzer import analyze_test_video
from database.senet_repository import persist_senet_sessions

MAX_VIDEO_BYTES = 250 * 1024 * 1024
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_SENET_CSV_BYTES = 20 * 1024 * 1024
SENET_PREVIEW_ROWS = 100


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


@app.post("/senet/import")
async def import_senet_csv(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a Senet CSV file.")
    try:
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "senet.csv"
            size = 0
            with csv_path.open("wb") as temporary:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_SENET_CSV_BYTES:
                        raise HTTPException(status_code=413, detail="CSV file exceeds 20 MB.")
                    temporary.write(chunk)
            sessions = load_sessions(csv_path)
        try:
            storage = persist_senet_sessions(sessions)
        except Exception as error:
            raise HTTPException(
                status_code=503,
                detail="Senet storage is unavailable. Verify DATABASE_URL and apply database/schema.sql.",
            ) from error

        preview = sessions.head(SENET_PREVIEW_ROWS).copy()
        preview["started_at"] = preview["started_at"].astype(str)
        preview["ended_at"] = preview["ended_at"].astype(str)
        return {
            "mode": "database_import" if storage["persisted"] else "preview_only",
            "persisted": storage["persisted"],
            "inserted": storage["inserted"],
            "already_present": storage["already_present"],
            "count": len(sessions),
            "preview_count": len(preview),
            "truncated": len(sessions) > len(preview),
            "summary": summarize_sessions(sessions),
            "rows": preview.to_dict(orient="records"),
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Invalid Senet CSV: {error}") from error


@app.post("/computer-vision/test-video")
async def analyze_test_video_upload(
    file: UploadFile = File(...),
    station_code: str = Form(default="TEST-PC", min_length=1, max_length=32),
    sample_interval_seconds: float = Form(default=2.0, gt=0, le=60),
) -> dict[str, object]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail="Upload an MP4, MOV, AVI, MKV, or WebM video.")
    station_code = station_code.strip()
    if not station_code:
        raise HTTPException(status_code=422, detail="Station code cannot be empty.")
    with tempfile.TemporaryDirectory() as temporary_directory:
        video_path = Path(temporary_directory) / f"test-video{suffix}"
        size = 0
        with video_path.open("wb") as temporary:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds 250 MB.")
                temporary.write(chunk)
        try:
            return analyze_test_video(
                video_path,
                station_code=station_code,
                sample_interval_seconds=sample_interval_seconds,
            )
        except ImportError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/senet/template.csv")
def senet_csv_template() -> Response:
    content = "external_id,station_code,started_at,ended_at,amount\nsession-001,PC-01,2026-01-15T10:00:00+00:00,2026-01-15T12:00:00+00:00,1500.00\n"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=senet_sessions_template.csv"},
    )


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(FRONTEND_PATH / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_PATH), name="static")
