"""Regression tests: diagnostic features must not invent telemetry evidence."""

import numpy as np
import pandas as pd

from src.ingestion.feature_builder import PhysicsFeatureBuilder
from src.ingestion.time_aligner import TimeGridAligner


def test_cell_delta_uses_valid_row_fallbacks_without_clipping():
    frame = pd.DataFrame({
        "hv_cell_v_max": [3.75, np.nan, 3.60, np.inf, 9.0, np.nan],
        "hv_cell_v_min": [3.70, 3.70, 3.70, 3.70, 3.0, np.nan],
        "hv_cell_delta_v": [0.02, 0.03, 0.04, 0.05, 0.06, -0.1],
    })
    out = PhysicsFeatureBuilder().compute_features(frame)
    np.testing.assert_allclose(out["hv_cell_delta_mv"], [50, 30, 40, 50, 60, np.nan], equal_nan=True)


def test_cell_delta_preserves_direct_millivolt_measurements():
    frame = pd.DataFrame({"hv_cell_delta_mv": [42.0, np.nan, -1.0, np.inf]})
    out = PhysicsFeatureBuilder().compute_features(frame)
    np.testing.assert_allclose(out["hv_cell_delta_mv"], [42, np.nan, np.nan, np.nan], equal_nan=True)


def test_raw_cell_readings_override_legacy_generated_millivolts():
    frame = pd.DataFrame({
        "hv_cell_delta_mv": [999.0, 999.0, 999.0, 999.0],
        "hv_cell_v_max": [3.75, np.nan, 3.60, np.nan],
        "hv_cell_v_min": [3.70, 3.70, 3.70, np.nan],
        "hv_cell_delta_v": [0.01, 0.02, np.nan, np.nan],
    })
    out = PhysicsFeatureBuilder().compute_features(frame)
    np.testing.assert_allclose(out["hv_cell_delta_mv"], [50, 20, np.nan, np.nan], equal_nan=True)
    approximate_legacy = pd.DataFrame({
        "hv_cell_delta_mv": [200.0], "hv_cell_v_avg": [3.7], "hv_cell_v_min": [3.6],
    })
    assert PhysicsFeatureBuilder().compute_features(approximate_legacy)["hv_cell_delta_mv"].isna().all()


def test_average_and_minimum_do_not_establish_exact_cell_spread():
    frame = pd.DataFrame({"hv_cell_v_avg": [3.7], "hv_cell_v_min": [3.6]})
    out = PhysicsFeatureBuilder().compute_features(frame)
    assert out["hv_cell_delta_mv"].isna().all()


def test_delta_smoothing_is_causal_and_does_not_fill_missing_values():
    frame = pd.DataFrame({"hv_cell_delta_v": [0.01, 0.01, np.nan, 0.4, np.nan]})
    out = PhysicsFeatureBuilder().compute_features(frame)
    assert out.loc[1, "hv_cell_delta_mv_smooth"] == 10.0
    assert out.loc[[2, 4], "hv_cell_delta_mv_smooth"].isna().all()


def test_resistance_has_no_synthetic_cold_or_warm_baseline():
    for temperature in [-10.0, 25.0]:
        frame = pd.DataFrame({
            "hv_pack_v": [222.0] * 12,
            "hv_pack_current_a": [0.0] * 12,
            "hv_pack_temp_c": [temperature] * 12,
        })
        out = PhysicsFeatureBuilder().compute_features(frame)
        assert out["hv_internal_resistance_mohm"].isna().all()


def test_resistance_exists_only_at_valid_transient_not_before_or_after():
    frame = pd.DataFrame({
        "timestamp_s": np.arange(12) * 0.25,
        "hv_pack_v": [222.0] * 4 + [220.0] * 8,
        "hv_pack_current_a": [0.0] * 4 + [10.0] * 8,
    })
    out = PhysicsFeatureBuilder().compute_features(frame)
    assert out.loc[:3, "hv_internal_resistance_mohm"].isna().all()
    np.testing.assert_allclose(out.loc[4:7, "hv_internal_resistance_mohm"], 200.0)
    assert out.loc[8:, "hv_internal_resistance_mohm"].isna().all()


def test_alignment_never_backfills_startup_jitter_from_the_future():
    frame = pd.DataFrame({"timestamp_s": [0.01, 0.5], "hv_cell_delta_v": [0.2, 0.01]})
    aligned = TimeGridAligner().align(frame)
    assert pd.isna(aligned.loc[0, "hv_cell_delta_v"])
    assert pd.isna(aligned.loc[0, "hv_cell_delta_v_source_timestamp_s"])


def test_alignment_tracks_original_observations_and_exact_fill_bound():
    frame = pd.DataFrame({
        "timestamp_s": [0.0, 0.5, 2.0],
        "hv_cell_delta_v": [0.2, np.nan, 0.01],
        "hv_pack_temp_c": [25.0, 26.0, 27.0],
    })
    aligned = TimeGridAligner(max_ffill_seconds=0.6).align(frame)
    assert aligned.loc[2, "hv_cell_delta_v"] == 0.2
    assert pd.isna(aligned.loc[3, "hv_cell_delta_v"])
    np.testing.assert_allclose(aligned.loc[:2, "hv_cell_delta_v_source_timestamp_s"], 0.0)
    assert pd.isna(aligned.loc[3, "hv_cell_delta_v_source_timestamp_s"])
    assert aligned.loc[2, "hv_pack_temp_c_source_timestamp_s"] == 0.5
    # Re-alignment must not launder held readings into new observations.
    again = TimeGridAligner(max_ffill_seconds=0.6).align(aligned)
    pd.testing.assert_frame_equal(aligned, again)


def test_alignment_keeps_complementary_same_time_module_updates():
    frame = pd.DataFrame({
        "timestamp_s": [0.0, 0.0, 0.25],
        "hv_cell_delta_v": [0.02, np.nan, 0.03],
        "hv_pack_temp_c": [np.nan, 25.0, 26.0],
    })
    aligned = TimeGridAligner().align(frame)
    assert aligned.loc[0, "hv_pack_temp_c"] == 25.0
    assert aligned.loc[0, "hv_cell_delta_v"] == 0.02


def test_cell_delta_provenance_follows_the_selected_fallback():
    frame = pd.DataFrame({
        "timestamp_s": [0.0, 0.5, 1.0, 2.0],
        "hv_cell_delta_v": [0.02, np.nan, 0.04, np.nan],
        "hv_cell_v_max": [np.nan, 3.75, np.nan, np.nan],
        "hv_cell_v_min": [np.nan, 3.70, np.nan, np.nan],
    })
    aligned = TimeGridAligner(max_ffill_seconds=0.25).align(frame)
    out = PhysicsFeatureBuilder().compute_features(aligned)
    np.testing.assert_allclose(out.loc[[0, 1, 2, 3, 4, 5], "hv_cell_delta_mv_source_timestamp_s"],
                               [0.0, 0.0, 0.5, 0.5, 1.0, 1.0])
    assert out.loc[6:, "hv_cell_delta_mv_source_timestamp_s"].isna().all()


def test_resistance_does_not_repeat_events_from_forward_filled_readings():
    frame = pd.DataFrame({
        "timestamp_s": [0.0, 1.0, 2.5],
        "hv_pack_v": [222.0, 220.0, 220.0],
        "hv_pack_current_a": [0.0, 10.0, 10.0],
    })
    aligned = TimeGridAligner().align(frame)
    out = PhysicsFeatureBuilder().compute_features(aligned)
    assert out.loc[4, "hv_internal_resistance_mohm"] == 200.0
    assert out.loc[5:, "hv_internal_resistance_mohm"].isna().all()


def test_resistance_does_not_bridge_missing_samples_or_time_gaps():
    frame = pd.DataFrame({
        "timestamp_s": [0.0, 0.25, 0.5, 0.75, 10.0],
        "hv_pack_v": [222.0, 222.0, np.nan, 222.0, 220.0],
        "hv_pack_current_a": [0.0, 0.0, np.nan, 0.0, 10.0],
    })
    out = PhysicsFeatureBuilder().compute_features(frame)
    assert out["hv_internal_resistance_mohm"].isna().all()
    frame.loc[2, ["hv_pack_v", "hv_pack_current_a"]] = [222.0, 0.0]
    out = PhysicsFeatureBuilder().compute_features(frame)
    assert out["hv_internal_resistance_mohm"].isna().all()
