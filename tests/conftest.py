"""Keep API tests from overwriting the user's saved telemetry or uploads."""
import shutil
import pytest


@pytest.fixture(autouse=True)
def isolate_api_storage(request, tmp_path, monkeypatch):
    if not request.node.path.name.startswith("test_api"):
        return
    import src.api.main as api
    from src.ingestion.storage_manager import StorageManager
    original_root = api.PROJECT_ROOT
    (tmp_path / "config").mkdir()
    shutil.copy2(original_root / "config" / "vehicle_profile.json", tmp_path / "config" / "vehicle_profile.json")
    monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(api, "storage", StorageManager(tmp_path / "sessions"))


# Tests that train a fresh model (tmp model dirs) use a small simulated set
# so the suite stays fast; the shipped model uses the full default.
from src.diagnostics.ml_isolator import MLFaultIsolator as _MLFaultIsolator
_MLFaultIsolator.TRAINING_DRIVES = 150
