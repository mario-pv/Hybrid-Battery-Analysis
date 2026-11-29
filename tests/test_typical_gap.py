"""Typical-gap (median) minor-imbalance check."""
import numpy as np
import pandas as pd
from src.diagnostics.rule_evaluator import RuleEvaluator


def _drive(delta, current):
    n = len(delta)
    return pd.DataFrame({
        "timestamp_s": np.arange(n) * 0.25, "engine_rpm": np.full(n, 1500.0),
        "v_12v_battery": np.full(n, 14.2), "hv_cell_delta_mv": delta,
        "hv_pack_current_a": current, "hv_pack_temp_c": np.full(n, 25.0),
        "ambient_temp_c": np.full(n, 20.0),
    })


def test_high_typical_gap_under_load_is_probable_minor_imbalance():
    # 84 mV all drive at 56 A stays under the 200 mV sliding limit, but the median is > 60 mV.
    res = RuleEvaluator().evaluate(_drive(np.full(400, 84.0), np.full(400, 56.0)))
    hv = res["hv_battery_pack"]
    assert hv["status"] == "EARLY_DEGRADATION"
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is False
    assert "typical gap 84 mV" in hv["summary"]


def test_short_accel_regen_spikes_do_not_alert():
    delta = np.full(400, 20.0)
    current = np.full(400, 3.0)
    delta[100:112] = 150.0; current[100:112] = 56.0    # hard acceleration
    delta[300:308] = 140.0; current[300:308] = -50.0   # regen braking
    hv = RuleEvaluator().evaluate(_drive(delta, current))["hv_battery_pack"]
    assert hv["status"] == "HEALTHY_NOMINAL"
