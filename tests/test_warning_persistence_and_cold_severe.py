"""WARNING needs sustained evidence; SEVERE limit rises for cold packs (condition C)."""

import numpy as np
import pandas as pd
import pytest

from src.diagnostics.rule_evaluator import RuleEvaluator


def drive(seconds=300.0, *, base=30.0, current=20.0, temp=25.0, step=0.25):
    t = np.arange(0.0, seconds, step)
    return pd.DataFrame({
        "timestamp_s": t,
        "hv_cell_delta_mv": base,
        "hv_pack_current_a": current,
        "hv_pack_temp_c": temp,
        "engine_rpm": 1500.0,
    })


def hold(df, start, length, delta=200.0):
    """Spread above the 20 A sliding scale (110 mV) for ``length`` seconds."""
    m = (df["timestamp_s"] >= start) & (df["timestamp_s"] < start + length)
    df.loc[m, "hv_cell_delta_mv"] = delta
    return df


def status(df):
    return RuleEvaluator().evaluate(df)["hv_battery_pack"]["status"]


def test_scattered_acceleration_spikes_stay_healthy():
    df = drive()
    for start in range(10, 290, 20):  # 14 spikes of 1 s each
        hold(df, start, 1.0)
    assert status(df) == "HEALTHY_NOMINAL"


@pytest.mark.parametrize("length,expected", [(20.0, "HEALTHY_NOMINAL"), (31.0, "EARLY_DEGRADATION")])
def test_single_episode_needs_30_seconds(length, expected):
    assert status(hold(drive(), 50, length)) == expected


@pytest.mark.parametrize("count,expected", [(2, "HEALTHY_NOMINAL"), (3, "EARLY_DEGRADATION")])
def test_repeated_medium_episodes(count, expected):
    df = drive()
    for i in range(count):
        hold(df, 20 + i * 60, 12.0)
    assert status(df) == expected


def test_median_above_60_is_warning_without_any_spikes():
    assert status(drive(base=70.0)) == "EARLY_DEGRADATION"


@pytest.mark.parametrize("temp,limit", [(25.0, 100.0), (15.0, 100.0), (11.5, 120.0), (8.0, 140.0), (0.0, 140.0)])
def test_severe_limit_scales_with_pack_temperature(temp, limit):
    assert RuleEvaluator().severe_threshold_mv(temp) == pytest.approx(limit)


@pytest.mark.parametrize("base,temp,expected", [
    (150.0, 5.0, "CRITICAL_CELL_FAILURE"),   # cold, like a1-nov24 (150 mV at 0-8 C)
    (130.0, 5.0, "EARLY_DEGRADATION"),       # cold, under the 140 mV cold limit
    (105.0, 25.0, "CRITICAL_CELL_FAILURE"),  # warm, over the 100 mV limit under load
])
def test_condition_c_sustained_drive_median(base, temp, expected):
    result = RuleEvaluator().evaluate(drive(base=base, current=30.0, temp=temp))
    assert result["hv_battery_pack"]["status"] == expected
    if expected == "CRITICAL_CELL_FAILURE":
        assert result["hv_battery_pack"]["severe_condition_c"] is True


def test_condition_c_needs_a_minute_of_driving():
    assert status(drive(30.0, base=150.0, current=30.0, temp=5.0)) == "EARLY_DEGRADATION"
