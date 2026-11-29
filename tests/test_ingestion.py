"""Unit tests for Stage 1, 2, and 3: Ingestion and Time-Grid Alignment."""

from pathlib import Path
import pytest
import pandas as pd
import numpy as np

from src.ingestion.forscan_parser import FORScanParser
from src.ingestion.time_aligner import TimeGridAligner
from src.ingestion.storage_manager import StorageManager
from src.ingestion.feature_builder import PhysicsFeatureBuilder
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


def test_forscan_parser_real_log_format(tmp_path: Path):
    """Verifies parsing of 1-line semicolon FORScan logs with time(ms), '-' missing values,
    mixed bracket headers like BATT_CHAR [SOC](%), and string state columns.
    """
    sample_csv = tmp_path / "real_forscan_sample.csv"
    sample_csv.write_text(
        "time(ms);V_BATT_BCM(V);BAT_ST_CHRG(%);BAT_CURRENT(A);EnableStat;LoVoltSet(V);ConvLoCurre(A);"
        "INT_TEMP(°C);INCAR_TEMP(°C);AAT(°C);BAT_PACK_VOLT(V);BATCURBECM(A);BATT_CHAR [SOC](%);"
        "HEV_BAT_AVG_V(V);HEV_BAT_MIN_V(V);HEV_BAT_VAR_V(V);H_BATT_TEMP(°C);POWRPCK_STATE;"
        "VSS(km/h);ECT(°C);DISCHARGELIM(kW);RPM(1/min)\n"
        "0;-;-;-;-;-;-;-;-;-;-;-;-;-;-;-;-;Like KOEO - Power Pack NOT Available;-;-;-;-\n"
        "250;12.60;90.0;-9.0;Disable;12.90;0.0;33;25;19;222.0;0.5;46.4;3.70;3.69;0.02;30;Like Crank - Start request in progress;0.0;70;25.0;0\n"
        "500;14.20;91.0;12.0;Enable;14.20;12.0;33;25;19;223.5;15.0;46.5;3.73;3.71;0.03;30;Like KOER - Power Pack Available;18.0;72;27.0;1200\n",
        encoding="utf-8",
    )

    parser = FORScanParser()
    df_parsed = parser.parse_file(sample_csv)

    assert len(df_parsed) == 3
    assert np.isclose(df_parsed["timestamp_s"].iloc[-1], 0.5, atol=1e-6)
    for expected_col in [
        "v_12v_battery",
        "lv_soc_pct",
        "lv_current_a",
        "dcdc_enable_stat",
        "dcdc_setpoint_v",
        "dcdc_out_current_a",
        "hv_pack_v",
        "hv_soc_pct",
        "hv_cell_v_avg",
        "hv_cell_v_min",
        "hv_cell_delta_v",
        "powerpack_state",
        "vehicle_speed_kmh",
        "engine_coolant_temp_c",
        "hv_discharge_limit_kw",
        "engine_rpm",
    ]:
        assert expected_col in df_parsed.columns

    # Check string state preservation and fallback delta calculation
    assert df_parsed["dcdc_enable_stat"].iloc[2] == "Enable"
    assert "KOER" in df_parsed["powerpack_state"].iloc[2]

    aligned = TimeGridAligner().align(df_parsed)
    featured = PhysicsFeatureBuilder().compute_features(aligned)
    assert np.isclose(featured["hv_cell_delta_mv"].iloc[-1], 30.0, atol=0.1)
    assert featured["drive_phase"].iloc[0] == "COLD_START_WAKEUP"


def test_forscan_integer_seconds_align_to_float_grid(tmp_path: Path):
    """Whole-second exports must align to the same 250 ms grid as decimal timestamps."""
    sample_csv = tmp_path / "integer_seconds.csv"
    sample_csv.write_text(
        "Time(s);V_BATT_BCM(V)\n"
        "0;12.6\n"
        "1;14.1\n"
        "2;14.2\n",
        encoding="utf-8",
    )

    parsed = FORScanParser().parse_file(sample_csv)
    aligned = TimeGridAligner().align(parsed)

    assert pd.api.types.is_float_dtype(parsed["timestamp_s"])
    np.testing.assert_allclose(aligned["timestamp_s"], np.arange(0.0, 2.25, 0.25))
    assert aligned["v_12v_battery"].iloc[-1] == 14.2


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


def test_time_grid_aligner_strict_forward_fill_bounds():
    """Ensures aligner strictly bounds forward fill (<=1.0s) so transient current spikes

    are not stretched across 2-second OBD2 USB adapter polling stutters.
    """
    aligner = TimeGridAligner(grid_step_s=0.250, max_forward_fill_seconds=1.0)

    # 80A current spike at t=1.0, followed by a 2.5 second polling stutter (no data until t=3.5)
    df = pd.DataFrame({
        "timestamp_s": [0.0, 1.0, 3.5],
        "hv_pack_current_a": [2.0, 80.0, 5.0],
    })

    aligned = aligner.align(df)

    # At t=1.00 through t=2.00 (within 1.0s window), current is filled with 80.0
    valid_spike_rows = aligned[(aligned["timestamp_s"] >= 1.0) & (aligned["timestamp_s"] <= 2.0)]
    assert len(valid_spike_rows) == 5
    assert (valid_spike_rows["hv_pack_current_a"] == 80.0).all()

    # Beyond 1.0s (t=2.25 to t=3.25), forward-fill MUST cease and remain NaN
    stutter_gap_rows = aligned[(aligned["timestamp_s"] > 2.0) & (aligned["timestamp_s"] < 3.5)]
    assert len(stutter_gap_rows) == 5
    assert stutter_gap_rows["hv_pack_current_a"].isna().all()

    # At t=3.50, new measurement arrives
    resumed_row = aligned[aligned["timestamp_s"] == 3.5]
    assert resumed_row["hv_pack_current_a"].iloc[0] == 5.0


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
