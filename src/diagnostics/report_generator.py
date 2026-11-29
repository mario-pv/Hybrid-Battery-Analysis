"""Synthesizes rule checks, advisory ML scores, and SHAP attributions into reports."""

from __future__ import annotations

from typing import Any, Dict


class DiagnosticReportGenerator:
    """Generates structured diagnostic reports in text, markdown, and JSON formats."""

    @staticmethod
    def generate(
        rule_results: Dict[str, Any],
        ml_results: Dict[str, Any],
        session_id: str = "Drive Session",
    ) -> Dict[str, Any]:
        """Use the deterministic HV verdict; retain ML output only as advice.

        ``confidence_pct`` remains as a compatibility key, but is null: rules
        do not measure a probability. Model scores have their own ML fields.
        """
        v_12v_info = rule_results.get("v_12v_system", {})
        hv_pack_info = rule_results.get("hv_battery_pack", {})
        labels = {
            "HEALTHY_NOMINAL": "High-Voltage Battery Pack Normal Operating Condition",
            "HEALTHY_COLD_RECOVERED": "High-Voltage Battery Pack Normal Operating Condition",
            "EARLY_DEGRADATION": "High-Voltage Battery Pack Early Degradation / Minor Imbalance",
            "CRITICAL_CELL_FAILURE": "High-Voltage Battery Pack Cell Group Failure / Severe Imbalance",
            "INSUFFICIENT_DATA": "High-Voltage Battery Pack — Insufficient Data",
        }
        hv_pack_status = hv_pack_info.get("status")
        if hv_pack_status not in labels:
            hv_pack_status = "INSUFFICIENT_DATA"
        diagnosis_label = labels[hv_pack_status]
        summary_line = f"Diagnosis (deterministic HV rules): {diagnosis_label}"
        ml_confidence_pct = ml_results.get("confidence_pct")
        ml_diagnosis_label = ml_results.get("diagnosis_label", "Unavailable")
        ml_advisory = {
            **ml_results,
            "advisory_only": True,
            "classification_basis": "advisory_ml",
            "confidence_interpretation": "uncalibrated_model_score",
        }

        # Missing subsystem data must not be described as nominal.
        v_12v_narrative = v_12v_info.get("details") or "12V evaluation details unavailable."
        hv_pack_narrative = hv_pack_info.get("details") or diagnosis_label
        advisory_note = (
            "ML scores and SHAP explain the advisory model, not the final HV verdict. "
            "Each score is not a calibrated probability of a real-world fault; "
            "the classifier was trained on synthetic scenarios."
        )

        markdown_text = f"""# Hybrid Battery Diagnostic Report
**Session Target:** `{session_id}`

### **{summary_line}**

* **12V System (BCM):** {v_12v_narrative}
* **High-Voltage Pack (BECM):** {hv_pack_narrative}

The HV cell verdict does not classify separate 12V or contactor safety risks.

---

### **ML Advisory — Model Score Breakdown**
{advisory_note}
"""
        if ml_results.get("imputed_input_columns"):
            imputed_str = ", ".join(f"`{c}`" for c in ml_results["imputed_input_columns"])
            markdown_text += f"\n* **Model-only defaults used for missing inputs:** {imputed_str}\n"

        markdown_text += f"""
**Advisory model label:** {ml_diagnosis_label}

| Advisory Hypothesis | Model Score |
| :--- | :--- |
"""
        for hyp, prob in ml_results.get("probability_breakdown", {}).items():
            bar_len = int(prob // 5)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            markdown_text += f"| {hyp} | `{bar}` **{prob:.1f}%** |\n"

        markdown_text += "\n### **Advisory ML Feature Attribution (SHAP)**\n"
        for item in ml_results.get("shap_attribution", [])[:5]:
            feat = item["feature"].replace("_", " ").title()
            markdown_text += f"- **{feat}:** `{item['value']}` (Impact: `{item['impact']:+.3f}`, {item['direction']} advisory model label)\n"

        if rule_results.get("findings"):
            markdown_text += "\n### **Deterministic ECU Threshold Alerts — By Subsystem**\n"
            for f in rule_results["findings"]:
                markdown_text += f"- `[{f['severity']}]` **{f['subsystem']}** ({f['code']}): {f['message']}\n"

        plain_text = (
            f"{summary_line}\n"
            f"12V System (BCM): {v_12v_narrative}\n"
            f"High-Voltage Pack (BECM): {hv_pack_narrative}\n"
            "The HV cell verdict does not classify separate 12V or contactor safety risks.\n"
        )
        for finding in rule_results.get("findings", []):
            plain_text += (
                f"[{finding['severity']}] {finding['subsystem']} "
                f"({finding['code']}): {finding['message']}\n"
            )

        return {
            "summary_line": summary_line,
            "plain_text": plain_text,
            "markdown": markdown_text,
            "confidence_pct": None,
            "diagnosis_label": diagnosis_label,
            "classification_basis": "deterministic_rules",
            "ml_confidence_pct": ml_confidence_pct,
            "ml_diagnosis_label": ml_diagnosis_label,
            "ml_advisory": ml_advisory,
            "v_12v_status": v_12v_info.get("status", "INSUFFICIENT_DATA"),
            "hv_pack_status": hv_pack_status,
            "rule_results": rule_results,
            "ml_results": ml_results,
        }

