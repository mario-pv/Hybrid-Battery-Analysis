"""Unit tests for FastAPI REST API endpoints."""

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_api_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["ml_model_loaded"] is True


def test_api_vehicle():
    res = client.get("/api/vehicle")
    assert res.status_code == 200
    data = res.json()
    assert data["vehicle"]["model"] == "Escape SE Hybrid"


def test_api_sessions_and_telemetry():
    res = client.get("/api/sessions")
    assert res.status_code == 200
    sessions = res.json()
    assert isinstance(sessions, list)
    if sessions:
        session_id = sessions[0]["session_id"]
        t_res = client.get(f"/api/telemetry/{session_id}?max_points=20")
        assert t_res.status_code == 200
        t_data = t_res.json()
        assert "data" in t_data
        assert len(t_data["data"]) > 0


def test_api_simulate_and_diagnose():
    req = {
        "scenario": "cold_morning",
        "duration_minutes": 5.0,
        "ambient_temp_c": -6.0,
        "initial_12v_battery_v": 12.1,
    }
    res = client.post("/api/simulate", json=req)
    assert res.status_code == 200
    sim_data = res.json()
    assert sim_data["status"] == "success"
    assert "session_id" in sim_data
    assert "diagnosis" in sim_data

    # Now call diagnose endpoint directly
    d_res = client.post(f"/api/diagnose/{sim_data['session_id']}")
    assert d_res.status_code == 200
    d_data = d_res.json()
    assert "confidence_pct" in d_data
    assert "probability_breakdown" in d_data


def test_frontend_root_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "Hybrid Battery Fault Isolator" in res.text
