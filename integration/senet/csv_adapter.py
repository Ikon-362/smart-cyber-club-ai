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
    return sessions
