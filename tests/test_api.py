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


def test_api_upload_integer_second_timestamps():
    """A whole-second CSV must reach diagnosis rather than returning alignment HTTP 422."""
    csv_data = (
        "Time(s);V_BATT_BCM(V);BAT_PACK_VOLT(V);BATCURBECM(A);"
        "HEV_BAT_VAR_V(V);H_BATT_TEMP(°C);AAT(°C);VSS(km/h)\n"
        "0;12.6;222;0;0.02;22;22;0\n"
        "1;14.1;221;10;0.02;22;22;0\n"
        "2;14.2;222;0;0.02;22;22;0\n"
    ).encode("utf-8")
    response = client.post(
        "/api/upload",
        files={"file": ("integer_seconds.csv", csv_data, "text/csv")},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "success"
    assert result["rows"] == 9
    assert result["diagnosis"]["shap_attribution"]
    telemetry = client.get(f"/api/telemetry/{result['session_id']}")
    assert telemetry.status_code == 200
    assert telemetry.json()["total_points"] == 9


def test_api_root():
    res = client.get("/")
    assert res.status_code == 200
    data = res.json()
    assert "Hybrid Battery Fault Isolator" in data["service"]
    assert data["docs"] == "/docs"
