"""Regressions for deterministic HV verdicts and advisory-only ML output."""

from copy import deepcopy

import pytest

from src.diagnostics.report_generator import DiagnosticReportGenerator


SEVERE_LABEL = "High-Voltage Battery Pack Cell Group Failure / Severe Imbalance"
MINOR_LABEL = "High-Voltage Battery Pack Early Degradation / Minor Imbalance"
HEALTHY_LABEL = "High-Voltage Battery Pack Normal Operating Condition"
INSUFFICIENT_LABEL = "High-Voltage Battery Pack — Insufficient Data"


def ml_prediction(label=SEVERE_LABEL, confidence=97.3):
    return {
        "predicted_class": "HIGH_VOLTAGE_BATTERY_PACK_FAILURE",
        "diagnosis_label": label,
        "confidence_pct": confidence,
        "probability_breakdown": {label: confidence, "Other hypotheses": 100 - confidence},
        "shap_attribution": [
            {"feature": "max_cell_delta_mv", "value": 340.0, "impact": 0.25, "direction": "supports"}
        ],
    }


def test_healthy_rule_verdict_cannot_inherit_severe_ml_label():
    rules = {"hv_battery_pack": {"status": "HEALTHY_NOMINAL", "details": "Cell spread is nominal."}}
    report = DiagnosticReportGenerator.generate(rules, ml_prediction())

    assert report["diagnosis_label"] == HEALTHY_LABEL
    assert report["hv_pack_status"] == "HEALTHY_NOMINAL"
    assert SEVERE_LABEL not in report["summary_line"]
    assert SEVERE_LABEL not in report["plain_text"]


@pytest.mark.parametrize(
    "status,label",
    [
        ("HEALTHY_NOMINAL", HEALTHY_LABEL),
        ("HEALTHY_COLD_RECOVERED", HEALTHY_LABEL),
        ("EARLY_DEGRADATION", MINOR_LABEL),
        ("CRITICAL_CELL_FAILURE", SEVERE_LABEL),
        ("INSUFFICIENT_DATA", INSUFFICIENT_LABEL),
        ("UNRECOGNIZED_STATUS", INSUFFICIENT_LABEL),
        (None, INSUFFICIENT_LABEL),
    ],
)
def test_all_final_verdicts_are_rules_only_without_fabricated_confidence(status, label):
    rules = {"hv_battery_pack": {"status": status}}
    ml = ml_prediction(confidence=42.5)
    original_rules, original_ml = deepcopy(rules), deepcopy(ml)

    report = DiagnosticReportGenerator.generate(rules, ml)

    assert report["diagnosis_label"] == label
    assert report["classification_basis"] == "deterministic_rules"
    assert report["confidence_pct"] is None
    assert report["ml_confidence_pct"] == 42.5
    assert report["ml_diagnosis_label"] == SEVERE_LABEL
    assert report["ml_results"] == ml
    assert report["ml_advisory"]["advisory_only"] is True
    assert report["ml_advisory"]["probability_breakdown"] == ml["probability_breakdown"]
    for text in (report["summary_line"], report["plain_text"], report["markdown"]):
        assert "% Probable" not in text
        assert "deterministic" in text.lower()
    assert "ML Advisory" in report["markdown"]
    assert "not a calibrated probability" in report["markdown"]
    assert "Advisory ML Feature Attribution" in report["markdown"]
    assert (rules, ml) == (original_rules, original_ml)


def test_absent_rule_results_are_insufficient_not_healthy():
    report = DiagnosticReportGenerator.generate({}, ml_prediction())

    assert report["hv_pack_status"] == "INSUFFICIENT_DATA"
    assert report["diagnosis_label"] == INSUFFICIENT_LABEL
    assert "nominal" not in report["plain_text"].lower()


def test_non_cell_safety_risks_stay_visible_without_escalating_hv_verdict():
    findings = [
        {"subsystem": "12V_BCM", "severity": "HIGH", "code": "RULE_12V_BROWNOUT", "message": "12V brownout detected."},
        {"subsystem": "HVIL_CONTACTOR", "severity": "CRITICAL", "code": "RULE_CONTACTOR_DROP_UNDER_MOTION", "message": "Contactors opened in motion."},
    ]
    rules = {
        "hv_battery_pack": {"status": "HEALTHY_NOMINAL", "details": "Cell spread nominal."},
        "v_12v_system": {"status": "CRITICAL_BROWNOUT", "details": "12V brownout detected."},
        "rule_flags": {"has_contactor_drop": True, "has_12v_critical_brownout": True},
        "findings": findings,
    }
    report = DiagnosticReportGenerator.generate(rules, ml_prediction())

    assert report["diagnosis_label"] == HEALTHY_LABEL
    assert "All Systems Healthy" not in report["summary_line"]
    assert report["v_12v_status"] == "CRITICAL_BROWNOUT"
    for finding in findings:
        assert finding["message"] in report["markdown"]
        assert finding["message"] in report["plain_text"]


@pytest.mark.parametrize("missing_style", ["absent", "nan", "infinite"])
def test_missing_ml_sensors_have_finite_advisory_fallbacks(missing_style):
    import numpy as np
    import pandas as pd
    from src.diagnostics.ml_isolator import MLFaultIsolator

    columns = ["v_12v_battery", "hv_cell_delta_mv", "hv_pack_temp_c", "ambient_temp_c", "hv_internal_resistance_mohm"]
    df = pd.DataFrame({"timestamp_s": [0.0, 1.0, 2.0]})
    if missing_style != "absent":
        for col in columns:
            df[col] = np.nan if missing_style == "nan" else np.inf
    ml = MLFaultIsolator.__new__(MLFaultIsolator)
    features = ml.extract_features(df)

    assert set(features) == set(ml.FEATURE_NAMES)
    assert all(np.isfinite(value) for value in features.values())
    assert features["warm_resistance_mohm"] == 120.0
    assert features["min_12v_startup_v"] == 12.6


@pytest.fixture(scope="module")
def advisory_model(tmp_path_factory):
    from src.diagnostics.ml_isolator import MLFaultIsolator
    return MLFaultIsolator(model_dir=tmp_path_factory.mktemp("report-ml-model"))


@pytest.mark.parametrize("missing_style", ["absent", "nan", "infinite"])
def test_predict_labels_imputed_inputs_and_keeps_model_scores_advisory(advisory_model, missing_style):
    import json
    import numpy as np
    import pandas as pd

    columns = ["v_12v_battery", "hv_cell_delta_mv", "hv_pack_temp_c", "ambient_temp_c", "hv_internal_resistance_mohm"]
    df = pd.DataFrame({"timestamp_s": [0.0, 1.0, 2.0]})
    if missing_style != "absent":
        for column in columns:
            df[column] = np.nan if missing_style == "nan" else np.inf
    original = df.copy(deep=True)

    result = advisory_model.predict(df)

    assert result["advisory_only"] is True
    assert result["classification_basis"] == "advisory_ml"
    assert result["confidence_interpretation"] == "uncalibrated_model_score"
    assert set(result["imputed_input_columns"]) == set(columns)
    json.dumps(result, allow_nan=False)
    pd.testing.assert_frame_equal(df, original)
    report = DiagnosticReportGenerator.generate({"hv_battery_pack": {"status": "INSUFFICIENT_DATA"}}, result)
    assert report["diagnosis_label"] == INSUFFICIENT_LABEL
    assert report["confidence_pct"] is None
    assert "Model-only defaults" in report["markdown"]
    assert "hv_internal_resistance_mohm" in report["markdown"]


def test_ml_predict_preserves_classifier_distribution_without_max_delta_override(advisory_model):
    import numpy as np
    import pandas as pd
    from src.diagnostics.ml_isolator import DIAGNOSTIC_CLASSES

    df = pd.DataFrame({
        "timestamp_s": [0.0, 1.0, 2.0],
        "hv_cell_delta_mv": [10.0, 800.0, 10.0],
        "hv_pack_current_a": [1.0, 100.0, 1.0],
        "hv_pack_temp_c": [20.0, 20.0, 20.0],
    })
    features = advisory_model.extract_features(df)
    vector = np.array([[features[key] for key in advisory_model.FEATURE_NAMES]])
    probs = advisory_model.classifier.predict_proba(vector)[0]
    expected_class = DIAGNOSTIC_CLASSES[int(np.argmax(probs))]

    result = advisory_model.predict(df)

    assert result["predicted_class"] == expected_class
    assert result["confidence_pct"] == round(float(np.max(probs)) * 100, 1)
    assert result["confidence_pct"] == result["probability_breakdown"][result["diagnosis_label"]]
    report = DiagnosticReportGenerator.generate({"hv_battery_pack": {"status": "EARLY_DEGRADATION"}}, result)
    assert report["diagnosis_label"] == MINOR_LABEL
