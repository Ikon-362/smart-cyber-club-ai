"""Persistence adapter for validated Senet CSV sessions."""

from __future__ import annotations

import os
from decimal import Decimal

import pandas as pd


INSERT_SESSION_SQL = """
INSERT INTO pos_sessions (external_id, station_code, started_at, ended_at, amount, source)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (external_id) DO NOTHING
"""


def persist_senet_sessions(sessions: pd.DataFrame) -> dict[str, object]:
    """Persist validated rows if DATABASE_URL is configured; conflicts are no-ops."""
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        return {"persisted": False, "inserted": 0, "already_present": 0}
    if sessions.empty:
        return {"persisted": True, "inserted": 0, "already_present": 0}

    try:
        import psycopg
    except ImportError as error:
        raise RuntimeError("Install psycopg to use Senet database import.") from error

    rows = [
        (
            str(row.external_id),
            str(row.station_code),
            row.started_at.to_pydatetime(),
            row.ended_at.to_pydatetime(),
            Decimal(str(row.amount)),
            "senet_csv",
        )
        for row in sessions.itertuples(index=False)
    ]
    with psycopg.connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.executemany(INSERT_SESSION_SQL, rows)
            inserted = max(0, cursor.rowcount)
    return {"persisted": True, "inserted": inserted, "already_present": len(rows) - inserted}
