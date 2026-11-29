"""Unit tests for Stage 4: Physics Feature Calculation."""

import pandas as pd
import numpy as np
from src.ingestion.feature_builder import PhysicsFeatureBuilder


def test_cell_voltage_spread_calculation():
    builder = PhysicsFeatureBuilder()
    df = pd.DataFrame({
        "timestamp_s": [0.0, 0.25, 0.50],
        "hv_cell_v_max": [3.720, 3.735, 3.750],
        "hv_cell_v_min": [3.705, 3.700, 3.650],
        "hv_pack_v": [278.0, 277.0, 275.0],
        "hv_pack_current_a": [10.0, 20.0, 45.0],
        "v_12v_battery": [12.4, 14.1, 14.2],
    })
    
    out = builder.compute_features(df)
    assert "hv_cell_delta_mv" in out.columns
    # Row 0: 3.720 - 3.705 = 0.015 V = 15 mV
    assert np.isclose(out["hv_cell_delta_mv"].iloc[0], 15.0, atol=0.1)
    # Row 1: 3.735 - 3.700 = 0.035 V = 35 mV
    assert np.isclose(out["hv_cell_delta_mv"].iloc[1], 35.0, atol=0.1)
    # Row 2: 3.750 - 3.650 = 0.100 V = 100 mV
    assert np.isclose(out["hv_cell_delta_mv"].iloc[2], 100.0, atol=0.1)


def test_drive_phase_classification():
    builder = PhysicsFeatureBuilder()
    df = pd.DataFrame({
        "timestamp_s": [2.0, 25.0, 45.0, 80.0],
        "vehicle_speed_kmh": [0.0, 0.0, 40.0, 50.0],
        "hv_pack_current_a": [1.0, 2.0, 35.0, -25.0],
        "v_12v_battery": [11.2, 14.2, 14.2, 14.2],
        "dcdc_out_v": [0.0, 14.2, 14.2, 14.2],
    })
    
    out = builder.compute_features(df)
    phases = out["drive_phase"].tolist()
    
    # Startup phase
    assert phases[0] == "COLD_START_WAKEUP"
    # Idle stop
    assert phases[1] == "IDLE_STOP"
    # Accel load
    assert phases[2] == "ACCEL_LOAD"
    # Regen braking
    assert phases[3] == "REGEN_BRAKING"


def test_drive_generator_pack_architecture_alignment():
    """Verifies simulator aligns with Ford Escape 60-cell 222V architecture."""
    from src.simulation.drive_generator import DriveGenerator
    gen = DriveGenerator()
    assert gen.nominal_pack_v == 222.0
    assert gen.cell_count == 60

    df = gen.generate_drive(duration_minutes=0.5, sample_hz=4.0)
    # Cell voltage should be around 222 / 60 = ~3.7 V
    assert 3.2 <= df["hv_cell_v_max"].mean() <= 4.2
    assert 180.0 <= df["hv_pack_v"].mean() <= 260.0

