from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_returns_ok() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_senet_import_returns_management_summary(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    response = TestClient(app).post(
        "/senet/import",
        files={"file": ("sessions.csv", "external_id,station_code,started_at,ended_at,amount\ns-1,PC-1,2026-01-15T10:00:00Z,2026-01-15T12:00:00Z,1500\n", "text/csv")},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["summary"] == {
        "session_count": 1,
        "revenue": 1500.0,
        "average_session_minutes": 120.0,
        "station_count": 1,
        "period_start": "2026-01-15T10:00:00+00:00",
        "period_end": "2026-01-15T12:00:00+00:00",
    }
    assert result["mode"] == "preview_only"
    assert result["persisted"] is False
    assert result["preview_count"] == 1


def test_senet_import_rejects_invalid_session() -> None:
    response = TestClient(app).post(
        "/senet/import",
        files={"file": ("sessions.csv", "external_id,station_code,started_at,ended_at,amount\ns-1,PC-1,2026-01-15T12:00:00Z,2026-01-15T10:00:00Z,1500\n", "text/csv")},
    )
    assert response.status_code == 400


def test_senet_import_requires_timezone_offsets() -> None:
    response = TestClient(app).post(
        "/senet/import",
        files={"file": ("sessions.csv", "external_id,station_code,started_at,ended_at,amount\ns-1,PC-1,2026-01-15T10:00:00,2026-01-15T11:00:00,100\n", "text/csv")},
    )
    assert response.status_code == 400
    assert "timezone" in response.json()["detail"]


def test_senet_import_rejects_duplicate_ids_after_trimming() -> None:
    response = TestClient(app).post(
        "/senet/import",
        files={"file": ("sessions.csv", "external_id,station_code,started_at,ended_at,amount\n s-1 ,PC-1,2026-01-15T10:00:00Z,2026-01-15T11:00:00Z,100\ns-1,PC-2,2026-01-15T11:00:00Z,2026-01-15T12:00:00Z,100\n", "text/csv")},
    )
    assert response.status_code == 400


def test_senet_import_reports_database_write(monkeypatch) -> None:
    import backend.app.main as main

    monkeypatch.setattr(
        main,
        "persist_senet_sessions",
        lambda sessions: {"persisted": True, "inserted": 1, "already_present": 0},
    )
    response = TestClient(app).post(
        "/senet/import",
        files={"file": ("sessions.csv", "external_id,station_code,started_at,ended_at,amount\ns-1,PC-1,2026-01-15T10:00:00Z,2026-01-15T12:00:00Z,1500\n", "text/csv")},
    )
    assert response.status_code == 200
    assert response.json()["mode"] == "database_import"
    assert response.json()["inserted"] == 1


def test_senet_import_reports_database_unavailable(monkeypatch) -> None:
    import backend.app.main as main

    def fail_storage(_sessions):
        raise RuntimeError("database offline")

    monkeypatch.setattr(main, "persist_senet_sessions", fail_storage)
    response = TestClient(app).post(
        "/senet/import",
        files={"file": ("sessions.csv", "external_id,station_code,started_at,ended_at,amount\ns-1,PC-1,2026-01-15T10:00:00Z,2026-01-15T12:00:00Z,1500\n", "text/csv")},
    )
    assert response.status_code == 503
    assert "DATABASE_URL" in response.json()["detail"]


def test_senet_template_is_downloadable() -> None:
    response = TestClient(app).get("/senet/template.csv")
    assert response.status_code == 200
    assert "external_id,station_code,started_at,ended_at,amount" in response.text
    assert "attachment" in response.headers["content-disposition"]


def test_test_video_rejects_unsupported_type() -> None:
    response = TestClient(app).post("/computer-vision/test-video", files={"file": ("image.png", b"image", "image/png")})
    assert response.status_code == 400


def test_test_video_returns_sampled_analysis(monkeypatch) -> None:
    import backend.app.main as main

    def fake_analyze(path, *, station_code, sample_interval_seconds):
        assert path.exists()
        return {"station_code": station_code, "sample_interval_seconds": sample_interval_seconds, "occupancy_labels_inferred": False, "observations": []}

    monkeypatch.setattr(main, "analyze_test_video", fake_analyze)
    response = TestClient(app).post(
        "/computer-vision/test-video",
        data={"station_code": "PC-07", "sample_interval_seconds": "1.5"},
        files={"file": ("sample.mp4", b"video", "video/mp4")},
    )
    assert response.status_code == 200
    assert response.json()["station_code"] == "PC-07"
    assert response.json()["sample_interval_seconds"] == 1.5
    assert response.json()["occupancy_labels_inferred"] is False


def test_test_video_enforces_upload_limit(monkeypatch) -> None:
    import backend.app.main as main

    monkeypatch.setattr(main, "MAX_VIDEO_BYTES", 2)
    response = TestClient(app).post(
        "/computer-vision/test-video",
        files={"file": ("sample.mp4", b"123", "video/mp4")},
    )
    assert response.status_code == 413
