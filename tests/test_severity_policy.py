"""Regression tests for evidence-gated HV severity (policy, not diagnosis)."""

import numpy as np
import pandas as pd
import pytest
import json


from src.diagnostics.rule_evaluator import RuleEvaluator


def frame(count=11, *, delta=110.0, current=2.0, temperature=20.0, rpm=1200.0):
    return pd.DataFrame({
        "timestamp_s": np.arange(count, dtype=float),
        "hv_cell_delta_mv": delta,
        "hv_pack_current_a": current,
        "hv_pack_temp_c": temperature,
        "engine_rpm": rpm,
    })


def test_one_warm_resting_spike_is_ignored():
    # Isolated spikes no longer raise WARNING; only sustained excess or a high median do.
    df = frame(delta=20.0)
    df.loc[5, "hv_cell_delta_mv"] = 200.0
    result = RuleEvaluator().evaluate(df)
    assert result["rule_flags"]["has_hv_critical_cell_failure"] is False
    assert result["hv_battery_pack"]["status"] == "HEALTHY_NOMINAL"


def critical(df, evaluator=None):
    return (evaluator or RuleEvaluator()).evaluate(df)["rule_flags"]["has_hv_critical_cell_failure"]


@pytest.mark.parametrize("rpm", [1200.0, np.nan, -1.0])
def test_startup_requires_observed_engine_off(rpm):
    assert critical(frame(temperature=10.0, rpm=rpm)) is False


@pytest.mark.parametrize("current", [5.01, -5.01, np.nan])
def test_startup_requires_observed_rest_current(current):
    assert critical(frame(temperature=10.0, rpm=0.0, current=current)) is False


def test_startup_median_rejects_one_spike_despite_high_session_median():
    df = frame(41, delta=120.0, temperature=10.0, rpm=0.0)
    df.loc[:15, "hv_cell_delta_mv"] = 20.0
    df.loc[0, "hv_cell_delta_mv"] = 80.0
    df.loc[16:, "hv_pack_current_a"] = 40.0
    assert critical(df) is False


def test_single_startup_sample_is_not_sufficient_even_with_high_session_median():
    df = frame(41, delta=120.0, temperature=10.0)
    df.loc[0, "engine_rpm"] = 0.0
    assert critical(df) is False


def test_startup_window_is_relative_to_first_timestamp_not_first_valid_delta():
    df = frame(41, temperature=10.0, rpm=0.0)
    df["timestamp_s"] += 500.0
    df.loc[:15, "hv_cell_delta_mv"] = np.nan
    assert critical(df) is False


@pytest.mark.parametrize("offset", [0.0, 500.0])
def test_condition_a_requires_robust_startup_and_session_medians(offset):
    # At a 10 C pack the temperature-scaled severe limit is ~129 mV.
    df = frame(41, delta=130.0, temperature=10.0, rpm=0.0)
    df["timestamp_s"] += offset
    df.loc[:15, "hv_cell_delta_mv"] = 60.0
    assert critical(df) is True


@pytest.mark.parametrize("delta,session", [(59.99, 110.0), (60.0, 99.99)])
def test_condition_a_threshold_boundaries(delta, session):
    df = frame(41, delta=session, temperature=10.0, rpm=0.0)
    df.loc[:15, "hv_cell_delta_mv"] = delta
    assert critical(df) is False


@pytest.mark.parametrize("column", ["timestamp_s", "hv_pack_current_a", "hv_pack_temp_c"])
def test_missing_required_b_input_never_assumed(column):
    assert critical(frame().drop(columns=column)) is False


@pytest.mark.parametrize("column", ["timestamp_s", "hv_pack_current_a", "hv_pack_temp_c", "hv_cell_delta_mv"])
def test_nonqualifying_row_breaks_b_window(column):
    df = frame()
    df.loc[5, column] = np.nan
    assert critical(df) is False


@pytest.mark.parametrize("column,value", [("hv_pack_current_a", 6.0), ("hv_pack_current_a", -6.0), ("hv_pack_temp_c", 14.99)])
def test_out_of_range_row_breaks_b_window(column, value):
    df = frame()
    df.loc[5, column] = value
    assert critical(df) is False


@pytest.mark.parametrize("times", [[0.0], [0.0, 10.0], [0.0, 3.0, 6.0, 9.0, 12.0], [0.0] * 20, list(np.arange(11) * 0.9)])
def test_b_requires_duration_count_and_bounded_observation_gaps(times):
    df = frame(len(times))
    df["timestamp_s"] = times
    assert critical(df) is False


def test_b_accepts_boundary_temperature_current_duration_and_delta():
    df = frame(delta=100.0, current=-5.0, temperature=15.0)
    assert critical(df) is True


def test_b_finds_sustained_window_within_long_otherwise_nominal_run():
    df = frame(101, delta=20.0)
    df.loc[40:50, "hv_cell_delta_mv"] = 100.0
    assert critical(df) is True


def test_b_rejects_two_point_median_trap_even_with_relaxed_gap_policy():
    rules = RuleEvaluator()
    rules.max_evidence_gap_s = 20.0
    df = frame(2, delta=[20.0, 200.0])
    df["timestamp_s"] = [0.0, 10.0]
    assert critical(df, rules) is False


def test_b_requires_strict_majority_not_half_high_median():
    rules = RuleEvaluator()
    rules.max_evidence_gap_s = 2.0
    df = frame(6, delta=[20.0, 20.0, 20.0, 200.0, 200.0, 200.0])
    df["timestamp_s"] *= 2.0
    assert critical(df, rules) is False


def test_dynamic_spread_has_no_severe_bypass():
    df = frame(delta=500.0, current=70.0)
    result = RuleEvaluator().evaluate(df)
    assert result["rule_flags"]["has_hv_critical_cell_failure"] is False
    assert result["hv_battery_pack"]["status"] == "EARLY_DEGRADATION"


@pytest.mark.parametrize("delta,current,minor", [(60.0, 0.0, False), (65.0, 2.0, False), (65.01, -2.0, True), (72.5, -5.0, False), (220.0, 75.0, False)])
def test_minor_sliding_scale_is_strict_and_absolute(delta, current, minor):
    # Boundary of the sliding scale, held for a sustained 35 s inside an
    # otherwise low 200 s drive so the median check does not participate.
    df = frame(801, delta=20.0, current=current, temperature=10.0)
    df["timestamp_s"] = df["timestamp_s"] * 0.25
    df.loc[100:240, "hv_cell_delta_mv"] = delta
    result = RuleEvaluator().evaluate(df)
    assert result["rule_flags"]["has_hv_early_degradation"] is minor
    assert result["rule_flags"]["has_hv_critical_cell_failure"] is False


@pytest.mark.parametrize("df", [pd.DataFrame(), frame(delta=np.nan), frame(delta=np.inf)])
def test_no_valid_delta_is_not_healthy(df):
    result = RuleEvaluator().evaluate(df)
    assert result["hv_battery_pack"]["status"] == "INSUFFICIENT_DATA"
    assert result["rule_flags"]["has_hv_critical_cell_failure"] is False


def test_unknown_current_high_delta_is_minor_with_missing_evidence():
    result = RuleEvaluator().evaluate(frame().drop(columns="hv_pack_current_a"))
    assert result["hv_battery_pack"]["status"] == "EARLY_DEGRADATION"
    assert result["hv_battery_pack"]["missing_evidence_reasons"]


def test_forward_filled_observation_timestamps_do_not_prove_persistence():
    df = frame(41)
    df["timestamp_s"] *= 0.25
    df["observed_timestamp_s"] = [0.0] * 40 + [10.0]
    assert critical(df) is False


def test_non_hv_safety_flags_remain_independent():
    df = frame(delta=20.0)
    df["v_12v_battery"] = 10.0
    df["vehicle_speed_kmh"] = 40.0
    df["hv_contactor_status"] = 0
    result = RuleEvaluator().evaluate(df)
    assert result["rule_flags"]["has_12v_critical_brownout"] is True
    assert result["rule_flags"]["has_contactor_drop"] is True
    assert result["rule_flags"]["has_hv_critical_cell_failure"] is False


def test_evidence_fields_are_machine_readable_and_json_safe():
    result = RuleEvaluator().evaluate(frame(delta=100.0, temperature=15.0, current=5.0))
    info = result["hv_battery_pack"]
    assert info["severe_condition_a"] is False
    assert info["severe_condition_b"] is True
    assert info["warm_steady_evidence"]["duration_s"] >= 10.0
    assert info["warm_steady_evidence"]["sample_count"] >= 5
    assert info["warm_steady_evidence"]["median_delta_mv"] == 100.0
    assert info["severity_thresholds"]["warm_persistence_s"] == 10.0
    json.dumps(result, allow_nan=False)
    json.dumps(RuleEvaluator().evaluate(pd.DataFrame()), allow_nan=False)


def test_policy_constants_can_be_overridden_in_profile(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"high_voltage_battery": {"severity_policy": {"warm_persistence_s": 12.0}}}))
    rules = RuleEvaluator(path)
    assert critical(frame(11), rules) is False
    assert critical(frame(13), rules) is True
