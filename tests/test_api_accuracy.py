"""API accuracy regressions; never write into the user's saved drives."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
import src.api.main as api
from src.ingestion.storage_manager import StorageManager


@pytest.fixture
def isolated_api(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "storage", StorageManager(tmp_path / "sessions"))
    monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
    return TestClient(api.app)


def test_missing_metadata_is_not_fabricated(tmp_path):
    meta = StorageManager(tmp_path).compute_session_metadata(pd.DataFrame({"timestamp_s": [0., 1.]}), "missing")
    for key in ("min_12v_v", "max_cell_delta_mv", "start_pack_temp_c", "end_pack_temp_c", "mean_ambient_temp_c", "max_internal_resistance_mohm"):
        assert meta[key] is None, key


def test_sampling_preserves_gap_boundaries_and_endpoints(isolated_api):
    n = 1000
    df = pd.DataFrame({"timestamp_s": np.arange(n, dtype=float) + 100., "hv_cell_delta_mv": np.full(n, 20.), "hv_pack_current_a": np.zeros(n)})
    df.loc[403:407, "hv_cell_delta_mv"] = np.nan
    df.loc[701, "hv_cell_delta_mv"] = 190.
    api.storage.save_session(df, "gaps")
    response = isolated_api.get("/api/telemetry/gaps?max_points=50")
    assert response.status_code == 200
    payload = response.json()
    rows = {r["timestamp_s"]: r for r in payload["data"]}
    assert 100. in rows and 1099. in rows
    assert 801. in rows
    assert 503. in rows and rows[503.]["hv_cell_delta_mv"] is None
    assert 507. in rows and rows[507.]["hv_cell_delta_mv"] is None
    assert payload["returned_points"] == len(rows)


@pytest.mark.parametrize("value", [0, -1, 1, 100001])
def test_sampling_rejects_invalid_budget(isolated_api, value):
    assert isolated_api.get(f"/api/telemetry/anything?max_points={value}").status_code == 422


def test_same_filename_uploads_do_not_overwrite(isolated_api):
    data = b"Time(s);HEV_BAT_VAR_V(V);BATCURBECM(A);H_BATT_TEMP(C)\n0;0.02;0;20\n1;0.02;0;20\n2;0.02;0;20\n"
    first = isolated_api.post("/api/upload", files={"file": ("repeat.csv", data, "text/csv")})
    second = isolated_api.post("/api/upload", files={"file": ("repeat.csv", data, "text/csv")})
    assert first.status_code == second.status_code == 200
    assert first.json()["session_id"] != second.json()["session_id"]
    for result in (first, second):
        sid = result.json()["session_id"]
        assert isolated_api.get(f"/api/telemetry/{sid}").status_code == 200
        diagnosis = isolated_api.post(f"/api/diagnose/{sid}").json()
        assert diagnosis["hv_battery_pack"]["status"] != "CRITICAL_CELL_FAILURE"
