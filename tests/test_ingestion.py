"""Unit tests for Stage 1, 2, and 3: Ingestion and Time-Grid Alignment."""

from pathlib import Path
import pytest
import pandas as pd
import numpy as np

from src.ingestion.forscan_parser import FORScanParser
from src.ingestion.time_aligner import TimeGridAligner
from src.ingestion.storage_manager import StorageManager
from src.simulation.drive_generator import DriveGenerator


def test_forscan_parser_detection_and_mapping(tmp_path: Path):
    generator = DriveGenerator()
    df_raw = generator.generate_drive(duration_minutes=1.0, ambient_temp_c=-5.0)
    
    test_csv = tmp_path / "test_forscan.csv"
    generator.export_forscan_csv(df_raw, test_csv, delimiter=";", two_line_header=True)
    
    parser = FORScanParser()
    delim, header_line, units = parser.detect_format(test_csv)
    
    assert delim == ";"
    assert header_line == 2
    
    df_parsed = parser.parse_file(test_csv)
    assert not df_parsed.empty
    assert "timestamp_s" in df_parsed.columns
    assert "hv_cell_v_max" in df_parsed.columns
    assert "v_12v_battery" in df_parsed.columns
    assert "hv_pack_temp_c" in df_parsed.columns


def test_time_grid_aligner_uniformity():
    aligner = TimeGridAligner(grid_step_s=0.250, max_ffill_seconds=1.5)
    
    # Staggered timestamps
    staggered_t = [0.010, 0.240, 0.520, 0.730, 1.050, 1.220, 1.500]
    df = pd.DataFrame({
        "timestamp_s": staggered_t,
        "v_12v_battery": [12.4, 12.3, 12.2, 14.1, 14.2, 14.2, 14.2],
        "hv_cell_v_max": [3.70, 3.71, 3.70, 3.69, 3.70, 3.71, 3.70],
    })
    
    aligned = aligner.align(df)
    assert not aligned.empty
    
    # Check that timestamps step by exactly 0.250
    diffs = np.diff(aligned["timestamp_s"].values)
    np.testing.assert_allclose(diffs, 0.250, atol=1e-4)


def test_storage_manager_roundtrip(tmp_path: Path):
    storage = StorageManager(storage_dir=tmp_path)
    df = pd.DataFrame({
        "timestamp_s": [0.0, 0.25, 0.5, 0.75, 1.0],
        "v_12v_battery": [12.4, 12.1, 11.2, 14.1, 14.2],
        "hv_cell_delta_mv": [12.0, 14.0, 15.0, 13.0, 12.0],
        "hv_pack_temp_c": [-5.0, -5.0, -5.0, -4.9, -4.9],
        "ambient_temp_c": [-6.0, -6.0, -6.0, -6.0, -6.0],
        "hv_internal_resistance_mohm": [350.0, 350.0, 350.0, 340.0, 340.0],
    })
    
    saved_path = storage.save_session(df, session_id="test_session")
    assert saved_path.exists()
    
    loaded_df, meta = storage.load_session(saved_path)
    assert len(loaded_df) == 5
    assert meta["session_id"] == "test_session"
    assert meta["min_12v_v"] == 11.2
    assert meta["flag_12v_brownout"] is True

