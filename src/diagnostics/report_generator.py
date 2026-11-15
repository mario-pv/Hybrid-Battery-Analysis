"""Diagnostic Report Generator (Stage 6 Diagnostics).

Synthesizes rule evaluation checks, ML root-cause classifications,
and SHAP feature attribution into executive-level automotive engineering reports.
"""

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
        """Synthesizes deterministic checks and ML inference into a unified diagnosis."""
        diagnosis_label = ml_results.get("diagnosis_label", "Undetermined")
        confidence_pct = ml_results.get("confidence_pct", 0.0)

        v_12v_info = rule_results.get("v_12v_system", {})
        hv_pack_info = rule_results.get("hv_battery_pack", {})

        # Build human-readable narrative blocks
        v_12v_narrative = v_12v_info.get("details", "12V system nominal.")
        hv_pack_narrative = hv_pack_info.get("details", "High-Voltage battery pack nominal.")

        # SHAP highlights
        shap_highlights = []
        for item in ml_results.get("shap_attribution", [])[:4]:
            feat = item["feature"].replace("_", " ").title()
            val = item["value"]
            shap_highlights.append(f"{feat}: {val} ({item['direction']} diagnosis)")

        # Formatted executive markdown
        markdown_text = f"""# Hybrid Battery Diagnostic Report
**Session Target:** `{session_id}`

### **Diagnosis: {confidence_pct:.0f}% Probable — {diagnosis_label}**

* **12V System (BCM):** {v_12v_narrative}
* **High-Voltage Pack (BECM):** {hv_pack_narrative}

---

### **Root-Cause Probability Breakdown**
| Diagnostic Hypothesis | Probability |
| :--- | :--- |
"""
        for hyp, prob in ml_results.get("probability_breakdown", {}).items():
            bar_len = int(prob // 5)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            markdown_text += f"| {hyp} | `{bar}` **{prob:.1f}%** |\n"

        markdown_text += f"""
### **Key Contributing Physics Drivers (SHAP Attribution)**
"""
        for item in ml_results.get("shap_attribution", [])[:5]:
            feat = item["feature"].replace("_", " ").title()
            markdown_text += f"- **{feat}:** `{item['value']}` (Impact: `{item['impact']:+.3f}`, {item['direction']})\n"

        if rule_results.get("findings"):
            markdown_text += "\n### **Deterministic ECU Threshold Alerts**\n"
            for f in rule_results["findings"]:
                markdown_text += f"- `[{f['severity']}]` **{f['subsystem']}** ({f['code']}): {f['message']}\n"

        # Formatted console plain text
        plain_text = (
            f"Diagnosis: {confidence_pct:.0f}% Probable — {diagnosis_label}\n"
            f"12V System (BCM): {v_12v_narrative}\n"
            f"High-Voltage Pack (BECM): {hv_pack_narrative}\n"
        )

        return {
            "summary_line": f"Diagnosis: {confidence_pct:.0f}% Probable — {diagnosis_label}",
            "plain_text": plain_text,
            "markdown": markdown_text,
            "confidence_pct": confidence_pct,
            "diagnosis_label": diagnosis_label,
            "v_12v_status": v_12v_info.get("status", "HEALTHY"),
            "hv_pack_status": hv_pack_info.get("status", "HEALTHY"),
            "rule_results": rule_results,
            "ml_results": ml_results,
        }

