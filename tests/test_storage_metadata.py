import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.ingestion.storage_manager import StorageManager


def test_listing_repairs_stale_metadata_once_and_hides_paths(tmp_path, monkeypatch):
    manager = StorageManager(tmp_path)
    frame = pd.DataFrame({"timestamp_s": [0.0, 4.0], "v_12v_battery": [12.4, 11.2]})
    path = tmp_path / "legacy_session.parquet"
    stale = {"metadata_version": 0, "session_id": "legacy_session", "rows": 999,
             "duration_seconds": 999, "file_path": "C:/private/server/path"}
    table = pa.Table.from_pandas(frame).replace_schema_metadata(
        {b"session_metadata": json.dumps(stale).encode()}
    )
    pq.write_table(table, path)
    (tmp_path / "legacy_session.json").write_text(json.dumps(stale), encoding="utf-8")
    # An orphan sidecar must never create a phantom session.
    (tmp_path / "phantom.json").write_text(json.dumps({"session_id": "phantom", "rows": 123}))

    first = manager.list_sessions()
    assert len(first) == 1
    assert first[0]["rows"] == 2
    assert first[0]["duration_seconds"] == 4.0
    assert first[0]["min_12v_v"] == 11.2
    assert "file_path" not in first[0]
    assert not (tmp_path / "legacy_session.json").exists()

    original_read = pq.ParquetFile.read
    reads = 0

    def counted_read(parquet_file, *args, **kwargs):
        nonlocal reads
        reads += 1
        return original_read(parquet_file, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read", counted_read)
    second = manager.list_sessions()
    assert second[0]["rows"] == 2
    assert reads == 0


def test_save_embeds_versioned_metadata_without_sidecar(tmp_path):
    manager = StorageManager(tmp_path)
    path = manager.save_session(pd.DataFrame({"timestamp_s": [0.0, 2.0]}), "new_session")
    metadata = json.loads(pq.read_schema(path).metadata[b"session_metadata"])
    assert metadata["metadata_version"] == StorageManager.METADATA_VERSION
    assert metadata["rows"] == 2
    assert not path.with_suffix(".json").exists()
    assert "file_path" not in manager.list_sessions()[0]
