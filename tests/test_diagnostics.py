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
    df = pd.DataFrame({
        "timestamp_s": [0.0, 5.0, 10.0, 20.0],
        "v_12v_battery": [12.4, 14.2, 14.2, 14.2],
        "hv_cell_delta_mv": [12.0, 45.0, 85.0, 120.0],  # > 60 mV DTC and > 100 mV critical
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

