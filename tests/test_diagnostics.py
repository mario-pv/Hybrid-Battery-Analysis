"""Unit tests for Stage 6: Diagnostic Rules and ML Isolation."""

import pandas as pd
import numpy as np
from src.diagnostics.rule_evaluator import RuleEvaluator
from src.diagnostics.ml_isolator import MLFaultIsolator
from src.diagnostics.report_generator import DiagnosticReportGenerator


def test_rule_evaluator_12v_stability_floor():
    rules = RuleEvaluator()
    # 12V battery drops to 11.1V during startup
    df = pd.DataFrame({
        "timestamp_s": [0.0, 1.5, 3.0, 10.0, 30.0],
        "v_12v_battery": [12.4, 11.1, 14.1, 14.2, 14.2],
        "hv_cell_delta_mv": [12.0, 13.0, 12.0, 14.0, 12.0],
        "hv_pack_temp_c": [-5.0, -5.0, -4.9, -4.5, 14.0],
        "ambient_temp_c": [-6.0, -6.0, -6.0, -6.0, -6.0],
    })
    
    res = rules.evaluate(df)
    assert res["rule_flags"]["has_12v_startup_dip"] is True
    assert res["v_12v_system"]["status"] == "DEGRADED_WAKEUP_DIP"
    assert "11.1" in res["v_12v_system"]["details"]


def test_rule_evaluator_cell_imbalance():
    rules = RuleEvaluator()
    # To qualify for Severe Condition A: startup spread >= 60mV, RPM==0, rest current <= 5A, and session median >= 100mV
    df = pd.DataFrame({
        "timestamp_s": [0.0, 5.0, 10.0, 20.0],
        "engine_rpm": [0.0, 0.0, 0.0, 0.0],
        "hv_pack_current_a": [1.0, 2.0, 2.0, 2.0],  # Rest current <= 5A
        "v_12v_battery": [12.4, 14.2, 14.2, 14.2],
        "hv_cell_delta_mv": [70.0, 105.0, 110.0, 120.0],  # startup >= 60mV, session median >= 100mV
        "hv_pack_temp_c": [20.0, 21.0, 22.0, 23.0],
        "ambient_temp_c": [20.0, 20.0, 20.0, 20.0],
    })
    
    res = rules.evaluate(df)
    assert res["rule_flags"]["has_hv_cell_imbalance"] is True
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is True
    assert res["hv_battery_pack"]["status"] == "CRITICAL_CELL_FAILURE"


def test_ml_isolator_inference_and_shap():
    ml = MLFaultIsolator()
    # Scenario: Cold morning with 11.1V drop and healthy HV pack
    df = pd.DataFrame({
        "timestamp_s": np.linspace(0, 1800, 7200),
        "v_12v_battery": np.concatenate([[12.4, 11.1, 14.1], np.full(7197, 14.2)]),
        "hv_cell_delta_mv": np.full(7200, 14.0),
        "hv_pack_temp_c": np.linspace(-6.0, 15.0, 7200),
        "ambient_temp_c": np.full(7200, -6.0),
        "hv_internal_resistance_mohm": np.linspace(380.0, 125.0, 7200),
    })
    
    pred = ml.predict(df)
    assert pred["predicted_class"] == "COLD_WEATHER_12V_BMS_WAKEUP_DROP"
    assert pred["confidence_pct"] >= 60.0
    assert len(pred["shap_attribution"]) > 0
    # SHAP should highlight startup 12V voltage
    features_in_shap = [item["feature"] for item in pred["shap_attribution"]]
    assert "min_12v_startup_v" in features_in_shap


def test_rule_evaluator_dynamic_load_filter_healthy_transient():
    """Verifies that transient 220mV cell delta under high current does not trigger false failure."""
    rules = RuleEvaluator()
    # Healthy vehicle under hard acceleration: 220mV spike under 75A, but only 18mV at idle (2A)
    df = pd.DataFrame({
        "timestamp_s": [0.0, 5.0, 10.0, 15.0, 20.0],
        "v_12v_battery": [12.4, 14.2, 14.2, 14.2, 14.2],
        "hv_cell_delta_mv": [15.0, 18.0, 220.0, 195.0, 16.0],
        "hv_pack_current_a": [1.5, 2.0, 75.0, 60.0, 3.0],
        "hv_pack_temp_c": [22.0, 22.0, 22.5, 23.0, 23.0],
        "ambient_temp_c": [20.0, 20.0, 20.0, 20.0, 20.0],
    })

    res = rules.evaluate(df)
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is False
    assert res["rule_flags"]["has_hv_cell_imbalance"] is False
    assert res["hv_battery_pack"]["status"] == "HEALTHY_NOMINAL"
    assert res["hv_battery_pack"]["steady_state_max_delta_mv"] == 18.0
    assert res["hv_battery_pack"]["dynamic_max_delta_mv"] == 220.0
    assert "Dynamic load filter prevented false positive" in res["hv_battery_pack"]["details"]


def test_rule_evaluator_steady_state_failure():
    """Verifies that sustained >100mV spread under warm steady state flags CRITICAL_CELL_FAILURE."""
    rules = RuleEvaluator()
    # 41 samples at 0.25s intervals = 10s continuous qualifying warm steady-state window with majority >= 100mV
    times = list(np.arange(41) * 0.25)
    df = pd.DataFrame({
        "timestamp_s": times,
        "engine_rpm": [1200.0] * 41,  # Engine running so it's not Condition A
        "v_12v_battery": [14.2] * 41,
        "hv_cell_delta_mv": [115.0] * 41,
        "hv_pack_current_a": [2.0] * 41,  # Steady state <= 5.0A
        "hv_pack_temp_c": [22.0] * 41,  # Warm >= 15°C
        "ambient_temp_c": [20.0] * 41,
    })

    res = rules.evaluate(df)
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is True
    assert res["hv_battery_pack"]["status"] == "CRITICAL_CELL_FAILURE"
    assert "Warm-Pack Steady-State" in res["hv_battery_pack"]["details"] or "condition B" in res["hv_battery_pack"]["details"]


def test_rule_evaluator_extreme_dynamic_failure():
    """Verifies that dynamic cell spread without meeting severe A or B flags early degradation (amber), NOT severe failure."""
    rules = RuleEvaluator()
    df = pd.DataFrame({
        "timestamp_s": [0.0, 5.0, 10.0],
        "v_12v_battery": [12.4, 14.2, 14.2],
        "hv_cell_delta_mv": [18.0, 340.0, 310.0],
        "hv_pack_current_a": [2.0, 70.0, 65.0],
        "hv_pack_temp_c": [22.0, 22.0, 22.5],
        "ambient_temp_c": [20.0, 20.0, 20.0],
    })

    res = rules.evaluate(df)
    # Under updated policy, high dynamic load without Condition A or sustained Condition B is Minor Alert (Early Degradation)
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is False
    assert res["rule_flags"]["has_hv_early_degradation"] is True
    assert res["hv_battery_pack"]["status"] == "EARLY_DEGRADATION"


def test_ml_isolator_model_persistence(tmp_path):
    """Verifies that model weights are saved to disk and loaded without retraining."""
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # First instance trains and saves
    ml1 = MLFaultIsolator(model_dir=model_dir)
    assert ml1.model_path.exists()
    assert ml1.classifier is not None
    assert ml1.explainer is not None

    # Second instance loads from saved weights
    ml2 = MLFaultIsolator(model_dir=model_dir)
    assert ml2.classifier is not None
    assert ml2.explainer is not None
    assert ml2.classifier.n_classes_ == 4
    assert len(ml2.class_names) == 4


def test_rule_evaluator_borderline_early_degradation_steady_state():
    """Verifies that borderline steady-state spread (60-100mV) triggers EARLY_DEGRADATION without critical failure."""
    rules = RuleEvaluator()
    # Steady state at 2.0A with 75mV spread (above 60mV early degradation, below 100mV critical)
    df = pd.DataFrame({
        "timestamp_s": [0.0, 5.0, 10.0],
        "v_12v_battery": [12.4, 14.2, 14.2],
        "hv_cell_delta_mv": [18.0, 75.0, 72.0],
        "hv_pack_current_a": [1.5, 2.0, 2.5],
        "hv_pack_temp_c": [22.0, 22.0, 22.5],
        "ambient_temp_c": [20.0, 20.0, 20.0],
    })

    res = rules.evaluate(df)
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is False
    assert res["rule_flags"]["has_hv_early_degradation"] is True
    assert res["rule_flags"]["has_hv_cell_imbalance"] is True
    assert res["hv_battery_pack"]["status"] == "EARLY_DEGRADATION"
    assert "Early Degradation" in res["hv_battery_pack"]["details"]


def test_rule_evaluator_borderline_early_degradation_sliding_scale():
    """Sustained spread above the sliding scale (60mV + 2.5mV/A) for >= 30 s triggers EARLY_DEGRADATION."""
    rules = RuleEvaluator()
    # At 40A current, dynamic limit is 60 + (40 * 2.5) = 160mV; 185mV held for 40 s exceeds it.
    t = np.arange(0.0, 200.0, 0.25)
    held = (t >= 50.0) & (t < 90.0)
    df = pd.DataFrame({
        "timestamp_s": t,
        "v_12v_battery": 14.2,
        "hv_cell_delta_mv": np.where(held, 185.0, 18.0),
        "hv_pack_current_a": np.where(held, 40.0, 2.0),
        "hv_pack_temp_c": 22.0,
        "ambient_temp_c": 20.0,
    })

    res = rules.evaluate(df)
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is False
    assert res["rule_flags"]["has_hv_early_degradation"] is True
    assert res["hv_battery_pack"]["status"] == "EARLY_DEGRADATION"
    assert "sliding scale" in res["hv_battery_pack"]["details"]


def test_rule_evaluator_severe_condition_a_engine_off_persistent():
    """Verifies Severe Condition A: startup delta >= 60mV AND session median >= 100mV."""
    rules = RuleEvaluator()
    # Provide RPM == 0 (engine off) or rely on rest current <= 5A across at least 3 samples / 1.0s
    df = pd.DataFrame({
        "timestamp_s": [0.0, 5.0, 10.0, 15.0, 20.0],
        "engine_rpm": [0.0, 0.0, 0.0, 0.0, 0.0],
        "v_12v_battery": [12.4, 14.2, 14.2, 14.2, 14.2],
        # Pack ~11 C -> temperature-scaled severe limit ~123 mV.
        "hv_cell_delta_mv": [75.0, 130.0, 135.0, 140.0, 125.0],
        "hv_pack_current_a": [1.0, 2.0, 2.0, 2.5, 2.0],
        "hv_pack_temp_c": [10.0, 10.5, 11.0, 11.0, 12.0],
        "ambient_temp_c": [8.0, 8.0, 8.0, 8.0, 8.0],
    })

    res = rules.evaluate(df)
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is True
    assert res["hv_battery_pack"]["status"] == "CRITICAL_CELL_FAILURE"
    assert "Engine-Off Imbalance" in res["hv_battery_pack"]["details"] or "condition A" in res["hv_battery_pack"]["details"]


def test_rule_evaluator_severe_condition_b_warm_steady_state():
    """Verifies Severe Condition B: warm pack (>= 15°C), steady state (<= 5A), sustained >= 10s & >= 5 samples, delta >= 100mV."""
    rules = RuleEvaluator()
    # Condition B requires sustained window: at least 10s and >= 5 distinct samples with majority >= 100mV
    times = list(np.arange(45) * 0.25)
    df = pd.DataFrame({
        "timestamp_s": times,
        "engine_rpm": [1200.0] * 45,  # Non-zero RPM ensures Condition A does not trigger
        "v_12v_battery": [14.2] * 45,
        "hv_cell_delta_mv": [110.0] * 45,
        "hv_pack_current_a": [2.0] * 45,  # All steady state <= 5.0A
        "hv_pack_temp_c": [19.0] * 45,  # Warm pack >= 15°C
        "ambient_temp_c": [18.0] * 45,
    })

    res = rules.evaluate(df)
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is True
    assert res["hv_battery_pack"]["status"] == "CRITICAL_CELL_FAILURE"
    assert "Warm-Pack Steady-State" in res["hv_battery_pack"]["details"] or "condition B" in res["hv_battery_pack"]["details"]


def test_rule_evaluator_startup_spike_does_not_trigger_severe_if_median_healthy():
    """Verifies that a 1-second startup glitch (e.g. 70mV) with healthy median does NOT trigger false severe failure."""
    rules = RuleEvaluator()
    # Startup spike at 70mV, but drops back to healthy 15-20mV across drive (median 18mV)
    df = pd.DataFrame({
        "timestamp_s": [0.0, 5.0, 10.0, 15.0, 20.0],
        "v_12v_battery": [12.4, 14.2, 14.2, 14.2, 14.2],
        "hv_cell_delta_mv": [70.0, 18.0, 16.0, 19.0, 18.0],
        "hv_pack_current_a": [1.0, 2.0, 2.0, 2.0, 2.0],
        "hv_pack_temp_c": [18.0, 18.0, 18.5, 18.5, 19.0],
        "ambient_temp_c": [18.0, 18.0, 18.0, 18.0, 18.0],
    })

    res = rules.evaluate(df)
    # Severe Condition A is false (median is only 18mV < 100mV)
    # Severe Condition B is false (warm steady delta reached 70mV < 100mV)
    assert res["rule_flags"]["has_hv_critical_cell_failure"] is False
    # A single startup glitch with a healthy median is not even a warning.
    assert res["hv_battery_pack"]["status"] == "HEALTHY_NOMINAL"


def test_condition_c_requires_contiguous_observed_severe_coverage():
    rules = RuleEvaluator()
    sparse = pd.DataFrame({
        "timestamp_s": [0.0, 60.0, 120.0],
        "hv_cell_delta_mv": [120.0, 120.0, 120.0],
        "hv_pack_current_a": [20.0, 20.0, 20.0],
        "hv_pack_temp_c": [20.0, 20.0, 20.0],
    })
    result = rules.evaluate(sparse)["hv_battery_pack"]
    assert result["severe_condition_c"] is False

    continuous = pd.DataFrame({
        "timestamp_s": np.arange(0.0, 61.0, 1.0),
        "hv_cell_delta_mv": 120.0,
        "hv_pack_current_a": 20.0,
        "hv_pack_temp_c": 20.0,
    })
    result = rules.evaluate(continuous)["hv_battery_pack"]
    assert result["severe_condition_c"] is True


def test_12v_startup_window_is_relative_to_session_origin():
    result = RuleEvaluator().evaluate(pd.DataFrame({
        "timestamp_s": [100.0, 101.0, 102.0, 116.0],
        "v_12v_battery": [12.4, 11.1, 14.1, 14.2],
        "hv_cell_delta_mv": [15.0] * 4,
    }))
    assert result["rule_flags"]["has_12v_startup_dip"] is True
    assert result["v_12v_system"]["startup_dip_v"] == 11.1


def test_12v_without_observed_startup_voltage_is_unknown():
    rules = RuleEvaluator()
    missing = rules.evaluate(pd.DataFrame({"timestamp_s": [0.0, 1.0]}))["v_12v_system"]
    assert missing["status"] == "UNKNOWN"
    assert missing["min_voltage"] is None
    assert missing["startup_dip_v"] is None

    outside_window = rules.evaluate(pd.DataFrame({
        "timestamp_s": [0.0, 20.0, 30.0], "v_12v_battery": [np.nan, 14.1, 14.2],
        "hv_cell_delta_mv": [15.0, 15.0, 15.0],
    }))["v_12v_system"]
    assert outside_window["status"] == "UNKNOWN"
    assert outside_window["min_voltage"] == 14.1
    assert outside_window["startup_dip_v"] is None



