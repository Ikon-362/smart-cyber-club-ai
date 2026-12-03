import sys
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd

from database.senet_repository import INSERT_SESSION_SQL, persist_senet_sessions


class FakeCursor:
    def __init__(self):
        self.rowcount = 1
        self.executed = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def executemany(self, query, rows):
        self.executed = (query, list(rows))


class FakeConnection:
    def __init__(self):
        self.fake_cursor = FakeCursor()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        return self.fake_cursor


def test_persist_senet_sessions_uses_idempotent_postgres_insert(monkeypatch) -> None:
    connection = FakeConnection()
    fake_psycopg = SimpleNamespace(connect=lambda url: connection)
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setenv("DATABASE_URL", "postgresql://test/db")
    sessions = pd.DataFrame(
        {
            "external_id": ["session-001"],
            "station_code": ["PC-01"],
            "started_at": [pd.Timestamp("2026-01-15T10:00:00Z")],
            "ended_at": [pd.Timestamp("2026-01-15T12:00:00Z")],
            "amount": [1500.0],
        }
    )

    result = persist_senet_sessions(sessions)

    query, rows = connection.fake_cursor.executed
    assert result == {"persisted": True, "inserted": 1, "already_present": 0}
    assert "ON CONFLICT (external_id) DO NOTHING" in query
    assert query == INSERT_SESSION_SQL
    assert rows[0][0:2] == ("session-001", "PC-01")
    assert rows[0][4] == Decimal("1500.0")


def test_persist_senet_sessions_without_database_is_preview_only(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    result = persist_senet_sessions(pd.DataFrame())

    assert result == {"persisted": False, "inserted": 0, "already_present": 0}
