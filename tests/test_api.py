from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_returns_ok() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_senet_import_returns_management_summary() -> None:
    response = TestClient(app).post(
        "/senet/import",
        files={"file": ("sessions.csv", "external_id,station_code,started_at,ended_at,amount\ns-1,PC-1,2026-01-15T10:00:00Z,2026-01-15T12:00:00Z,1500\n", "text/csv")},
    )
    assert response.status_code == 200
    assert response.json()["summary"] == {"session_count": 1, "revenue": 1500.0, "average_session_minutes": 120.0, "station_count": 1}


def test_senet_import_rejects_invalid_session() -> None:
    response = TestClient(app).post(
        "/senet/import",
        files={"file": ("sessions.csv", "external_id,station_code,started_at,ended_at,amount\ns-1,PC-1,2026-01-15T12:00:00Z,2026-01-15T10:00:00Z,1500\n", "text/csv")},
    )
    assert response.status_code == 400


def test_test_video_rejects_unsupported_type() -> None:
    response = TestClient(app).post("/computer-vision/test-video", files={"file": ("image.png", b"image", "image/png")})
    assert response.status_code == 400
