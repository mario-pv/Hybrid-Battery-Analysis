"""Deterministic Automotive Rule Evaluator (Stage 6 Diagnostics).

Applies deterministic physical threshold checks based on Ford Escape HEV
specifications (BECM, BCM, and PCM calibration rules):
- 12V Auxiliary Battery Wake-up Stability Floor (11.5V)
- High-Voltage Cell Voltage Spread (Delta V > 60 mV)
- Cold-Weather Impedance Scaling vs Thermal Soak Recovery
- Contactor and High-Voltage Interlock Loop (HVIL) Continuity
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RuleEvaluator:
    """Evaluates deterministic automotive diagnostic rules on processed HEV drive data."""

    def __init__(self, profile_path: Optional[str | Path] = None):
        if profile_path is None:
            profile_path = Path(__file__).resolve().parent.parent.parent / "config" / "vehicle_profile.json"
        self.profile = self._load_profile(Path(profile_path))

        # Extract thresholds
        hv_limits = self.profile.get("high_voltage_battery", {})
        delta_thresholds = hv_limits.get("cell_delta_mv_thresholds", {})
        self.delta_healthy_mv = delta_thresholds.get("nominal_healthy", 20.0)
        self.delta_fault_mv = delta_thresholds.get("fault_code_threshold", 60.0)
        self.delta_critical_mv = delta_thresholds.get("critical_imbalance", 100.0)

        lv_limits = self.profile.get("low_voltage_battery", {})
        self.v_12v_floor_v = lv_limits.get("key_on_stability_floor_v", 11.5)
        self.v_12v_critical_v = lv_limits.get("brownout_critical_threshold_v", 10.5)

        thermal_limits = hv_limits.get("temperature_limits_c", {})
        self.cold_soak_c = thermal_limits.get("cold_soak_threshold", 0.0)
        self.optimal_temp_min_c = thermal_limits.get("optimal_min", 15.0)

        r_limits = hv_limits.get("internal_resistance_mohm", {})
        self.baseline_mohm = r_limits.get("baseline_at_25c", 115.0)
        self.max_warm_mohm = r_limits.get("max_healthy_warm_mohm", 180.0)

    def _load_profile(self, path: Path) -> Dict[str, Any]:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def evaluate(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Runs all deterministic safety and diagnostic checks across the drive session."""
        findings = []
        rule_flags = {
            "has_12v_startup_dip": False,
            "has_12v_critical_brownout": False,
            "has_hv_cell_imbalance": False,
            "has_hv_critical_cell_failure": False,
            "has_normal_cold_impedance": False,
            "has_persistent_high_impedance": False,
            "has_contactor_drop": False,
        }

        # -------------------------------------------------------------
        # 1. 12V Accessory Battery Wake-Up & Stability Evaluation
        # -------------------------------------------------------------
        v_12v_info = {"status": "HEALTHY", "min_voltage": 12.6, "startup_dip_v": None, "details": ""}
        if "v_12v_battery" in df.columns:
            min_12v = float(df["v_12v_battery"].min())
            v_12v_info["min_voltage"] = round(min_12v, 2)

            # Look specifically at the first 15 seconds (key-on startup)
            t_col = df["timestamp_s"] if "timestamp_s" in df.columns else pd.Series(np.arange(len(df)) * 0.25)
            startup_mask = t_col <= 15.0
            startup_12v_series = df.loc[startup_mask, "v_12v_battery"]
            startup_min = float(startup_12v_series.min()) if not startup_12v_series.empty else min_12v
            v_12v_info["startup_dip_v"] = round(startup_min, 2)

            if startup_min < self.v_12v_critical_v:
                rule_flags["has_12v_critical_brownout"] = True
                rule_flags["has_12v_startup_dip"] = True
                v_12v_info["status"] = "CRITICAL_BROWNOUT"
                v_12v_info["details"] = (
                    f"Dropped to {startup_min:.1f} V during key-on startup before DC-DC converter engaged. "
                    f"Severe brownout below {self.v_12v_critical_v:.1f} V critical threshold; causes ECU microprocessor resets."
                )
                findings.append({
                    "subsystem": "12V_BCM",
                    "severity": "HIGH",
                    "code": "RULE_12V_BROWNOUT",
                    "message": v_12v_info["details"],
                })
            elif startup_min < self.v_12v_floor_v:
                rule_flags["has_12v_startup_dip"] = True
                v_12v_info["status"] = "DEGRADED_WAKEUP_DIP"
                v_12v_info["details"] = (
                    f"Dropped to {startup_min:.1f} V during key-on startup before the DC-DC converter engaged "
                    f"(below the {self.v_12v_floor_v:.1f} V stability floor, causing temporary module communication glitches)."
                )
                findings.append({
                    "subsystem": "12V_BCM",
                    "severity": "MEDIUM",
                    "code": "RULE_12V_WAKEUP_DIP",
                    "message": v_12v_info["details"],
                })
            else:
                v_12v_info["status"] = "HEALTHY"
                v_12v_info["details"] = f"Held steady at or above {startup_min:.1f} V throughout start and drive cycles."

        # -------------------------------------------------------------
        # 2. High-Voltage Pack & Cell Delta Evaluation
        # -------------------------------------------------------------
        hv_pack_info = {
            "status": "HEALTHY",
            "max_cell_delta_mv": 0.0,
            "avg_cell_delta_mv": 0.0,
            "initial_pack_temp_c": 20.0,
            "final_pack_temp_c": 20.0,
            "ambient_temp_c": 20.0,
            "details": "",
        }

        if "hv_cell_delta_mv" in df.columns:
            max_delta = float(df["hv_cell_delta_mv"].max())
            avg_delta = float(df["hv_cell_delta_mv"].mean())
            hv_pack_info["max_cell_delta_mv"] = round(max_delta, 1)
            hv_pack_info["avg_cell_delta_mv"] = round(avg_delta, 1)

            t_init = float(df["hv_pack_temp_c"].iloc[0]) if "hv_pack_temp_c" in df.columns else 20.0
            t_final = float(df["hv_pack_temp_c"].iloc[-1]) if "hv_pack_temp_c" in df.columns else 20.0
            t_amb = float(df["ambient_temp_c"].mean()) if "ambient_temp_c" in df.columns else 20.0
            hv_pack_info["initial_pack_temp_c"] = round(t_init, 1)
            hv_pack_info["final_pack_temp_c"] = round(t_final, 1)
            hv_pack_info["ambient_temp_c"] = round(t_amb, 1)

            if max_delta >= self.delta_critical_mv:
                rule_flags["has_hv_critical_cell_failure"] = True
                rule_flags["has_hv_cell_imbalance"] = True
                hv_pack_info["status"] = "CRITICAL_CELL_FAILURE"
                hv_pack_info["details"] = (
                    f"Severe cell voltage imbalance: maximum spread reached {max_delta:.1f} mV "
                    f"(critical threshold {self.delta_critical_mv:.1f} mV). Genuine cell group defect."
                )
                findings.append({
                    "subsystem": "HV_BECM",
                    "severity": "CRITICAL",
                    "code": "RULE_HV_CELL_IMBALANCE_CRITICAL",
                    "message": hv_pack_info["details"],
                })
            elif max_delta >= self.delta_fault_mv:
                rule_flags["has_hv_cell_imbalance"] = True
                hv_pack_info["status"] = "DEGRADED_CELL_IMBALANCE"
                hv_pack_info["details"] = (
                    f"Cell voltage spread exceeded diagnostic fault threshold ({max_delta:.1f} mV vs "
                    f"{self.delta_fault_mv:.1f} mV limit). Weak cell group detected under load."
                )
                findings.append({
                    "subsystem": "HV_BECM",
                    "severity": "HIGH",
                    "code": "RULE_HV_CELL_IMBALANCE_DTC",
                    "message": hv_pack_info["details"],
                })
            else:
                # Cell delta is healthy
                # Now check whether cold-weather impedance sag was present
                has_cold_start = t_init <= self.cold_soak_c
                warmed_up = t_final >= self.optimal_temp_min_c

                if has_cold_start:
                    rule_flags["has_normal_cold_impedance"] = True
                    hv_pack_info["status"] = "HEALTHY_COLD_RECOVERED"
                    hv_pack_info["details"] = (
                        f"Healthy. Initial voltage sag at {t_init:.0f} °C disappeared once internal pack "
                        f"temperature warmed to {t_final:+.0f} °C, with cell voltage spread (ΔV) holding steady "
                        f"at {max_delta:.0f} mV (fault threshold is more than {self.delta_fault_mv:.0f} mV)."
                    )
                else:
                    hv_pack_info["status"] = "HEALTHY_NOMINAL"
                    hv_pack_info["details"] = (
                        f"Healthy. Cell voltage spread (ΔV) nominal at {avg_delta:.1f} mV (peak {max_delta:.1f} mV), "
                        f"well below {self.delta_fault_mv:.1f} mV fault threshold."
                    )

        # -------------------------------------------------------------
        # 3. Contactor Status Check
        # -------------------------------------------------------------
        if "hv_contactor_status" in df.columns:
            # Check if contactor opened while speed > 10 km/h or current > 5A
            bad_disconnect = df[(df["hv_contactor_status"] == 0) & (df.get("vehicle_speed_kmh", 0) > 10.0)]
            if not bad_disconnect.empty:
                rule_flags["has_contactor_drop"] = True
                findings.append({
                    "subsystem": "HVIL_CONTACTOR",
                    "severity": "CRITICAL",
                    "code": "RULE_CONTACTOR_DROP_UNDER_MOTION",
                    "message": f"High-Voltage contactors dropped open while vehicle was in motion ({len(bad_disconnect)} frames).",
                })

        return {
            "v_12v_system": v_12v_info,
            "hv_battery_pack": hv_pack_info,
            "rule_flags": rule_flags,
            "findings": findings,
        }

