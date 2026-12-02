"""CSV import contract for exported Senet POS sessions."""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"external_id", "station_code", "started_at", "ended_at", "amount"}


def load_sessions(path: str | Path) -> pd.DataFrame:
    sessions = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(sessions.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Senet CSV is missing required columns: {missing}")
    sessions["started_at"] = pd.to_datetime(sessions["started_at"], utc=True)
    sessions["ended_at"] = pd.to_datetime(sessions["ended_at"], utc=True)
    sessions["amount"] = pd.to_numeric(sessions["amount"], errors="raise")
    if sessions["external_id"].isna().any() or sessions["external_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Senet CSV contains an empty external_id")
    if sessions["external_id"].duplicated().any():
        raise ValueError("Senet CSV contains duplicate external_id values")
    if sessions["station_code"].isna().any() or sessions["station_code"].astype(str).str.strip().eq("").any():
        raise ValueError("Senet CSV contains an empty station_code")
    if sessions["started_at"].isna().any() or sessions["ended_at"].isna().any():
        raise ValueError("Senet CSV contains an invalid session timestamp")
    if (sessions["ended_at"] < sessions["started_at"]).any():
        raise ValueError("Senet CSV contains a session ending before it started")
    if sessions["amount"].isna().any() or (sessions["amount"] < 0).any():
        raise ValueError("Senet CSV contains an invalid amount")
    return sessions


def summarize_sessions(sessions: pd.DataFrame) -> dict[str, object]:
    if sessions.empty:
        return {"session_count": 0, "revenue": 0.0, "average_session_minutes": 0.0, "station_count": 0}
    duration = (sessions["ended_at"] - sessions["started_at"]).dt.total_seconds() / 60
    return {
        "session_count": int(len(sessions)),
        "revenue": round(float(sessions["amount"].sum()), 2),
        "average_session_minutes": round(float(duration.mean()), 2),
        "station_count": int(sessions["station_code"].nunique()),
    }
