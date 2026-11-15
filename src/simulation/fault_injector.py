"""Synthetic Fault Injection Engine (Stage 3 Simulation).

Injects realistic failure modes into baseline HEV drive cycles:
1. 12V BMS Wake-Up Brownout: 12V battery dips below stability floor (11.1V)
   during initial key-on boot before DC-DC engages, causing false BECM DTCs.
2. Cold-Soak HV Impedance Sag: High ohmic resistance at sub-zero temperatures
   with symmetric cell voltages (normal physics, self-resolving with thermal warmup).
3. Defective Cell Group Degradation: Genuine lithium-ion hardware failure where
   a weak cell group sags under load (dV > 60-120 mV) regardless of pack temperature.
4. Contactor / Interlock Fault: Contactor opens or chatters under load.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FaultInjector:
    """Injects physics-based faults into healthy vehicle drive logs."""

    def __init__(self, vehicle_profile: Optional[Dict[str, Any]] = None):
        self.profile = vehicle_profile or {}

    def inject_12v_wakeup_brownout(
        self,
        df: pd.DataFrame,
        dip_voltage_v: float = 11.1,
        dip_duration_s: float = 2.2,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Simulates an aged 12V AGM accessory battery brownout during key-on boot.

        HV cells remain healthy. Emulates conditions behind Ford Recall 23S33 / DTC P0A1F.
        """
        out = df.copy()
        t = out["timestamp_s"].values if "timestamp_s" in out.columns else np.arange(len(out)) * 0.25

        # Identify key-on wake-up window (typically 0.8s to 3.5s)
        mask = (t >= 0.8) & (t <= (0.8 + dip_duration_s))
        
        # Inject dip: parabolic sag down to dip_voltage_v
        if np.any(mask):
            t_win = t[mask]
            norm_t = (t_win - t_win[0]) / (t_win[-1] - t_win[0] + 1e-6)
            sag_shape = 4.0 * norm_t * (1.0 - norm_t)  # peaks at 1.0 in middle
            
            orig_v = out.loc[mask, "v_12v_battery"].values
            drop_amount = np.maximum(0.0, orig_v - dip_voltage_v)
            out.loc[mask, "v_12v_battery"] = np.round(orig_v - (drop_amount * sag_shape), 3)

        fault_metadata = {
            "injected_fault": "WEAK_12V_BMS_WAKEOUT_BROWNOUT",
            "ground_truth": "COLD_WEATHER_12V_BMS_WAKEUP_DROP",
            "dip_min_v": float(dip_voltage_v),
            "dip_duration_s": float(dip_duration_s),
            "simulated_dtc": "P0A1F (Battery Energy Control Module Internal Performance / Low Supply Voltage)",
            "hv_hardware_defective": False,
        }
        return out, fault_metadata

    def inject_cold_soak_sag(
        self,
        df: pd.DataFrame,
        start_ambient_c: float = -8.0,
        elevated_r_multiplier: float = 2.8,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Simulates extreme cold-weather electrochemical impedance.

        Both cells drop together (low delta V <= 15 mV). As battery warms up,
        impedance self-normalizes.
        """
        out = df.copy()
        t = out["timestamp_s"].values if "timestamp_s" in out.columns else np.arange(len(out)) * 0.25
        t_minutes = t / 60.0

        # Ambient & initial pack temp
        out["ambient_temp_c"] = start_ambient_c
        # Cold pack warms up slowly from -8C to +14C over 25 mins
        pack_temp = start_ambient_c + (16.0 - start_ambient_c) * (1.0 - np.exp(-t_minutes / 20.0))
        out["hv_pack_temp_c"] = np.round(pack_temp, 2)

        # Dynamic resistance scale: high when cold, normal when warm
        cold_scale = 1.0 + np.maximum(0.0, (15.0 - pack_temp) / 20.0) * (elevated_r_multiplier - 1.0)
        
        # Extra pack voltage drop under discharge current: dV = I * R_extra
        i_pack = out["hv_pack_current_a"].values if "hv_pack_current_a" in out.columns else np.zeros(len(out))
        extra_sag_v = (i_pack * (0.120 * (cold_scale - 1.0)))

        out["hv_pack_v"] = np.round(out["hv_pack_v"] - extra_sag_v, 2)
        # Symmetrical cell drop across all 75 cells -> cell delta remains small
        extra_cell_drop = extra_sag_v / 75.0
        out["hv_cell_v_max"] = np.round(out["hv_cell_v_max"] - extra_cell_drop, 4)
        out["hv_cell_v_min"] = np.round(out["hv_cell_v_min"] - extra_cell_drop, 4)

        fault_metadata = {
            "injected_fault": "NORMAL_COLD_SOAK_IMPEDANCE_SAG",
            "ground_truth": "NORMAL_COLD_WEATHER_PHYSICS",
            "start_ambient_c": float(start_ambient_c),
            "max_r_multiplier": float(elevated_r_multiplier),
            "simulated_dtc": "None (or transient P0B24 false alert if misdiagnosed)",
            "hv_hardware_defective": False,
        }
        return out, fault_metadata

    def inject_cell_imbalance_failure(
        self,
        df: pd.DataFrame,
        degraded_cell_resistance_increase_ohm: float = 0.0022,  # 2.2 mOhm extra on single cell
        capacity_fade_pct: float = 15.0,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Simulates genuine hardware failure: a weak / high-resistance cell group.

        Under acceleration loads, this single cell sags noticeably, causing
        hv_cell_delta_mv to exceed the 60 mV DTC threshold (typically 70-130 mV)
        even at warm operating temps.
        """
        out = df.copy()
        i_pack = out["hv_pack_current_a"].values if "hv_pack_current_a" in out.columns else np.zeros(len(out))

        # Degraded cell group sags proportionally to discharge current: dV_cell = I * R_extra + base_offset
        current_load = np.maximum(0.0, i_pack)
        cell_drop_v = (current_load * degraded_cell_resistance_increase_ohm) + (capacity_fade_pct * 0.001)

        # Apply to minimum cell voltage (the weak cell)
        out["hv_cell_v_min"] = np.round(out["hv_cell_v_min"] - cell_drop_v, 4)
        out["hv_pack_v"] = np.round(out["hv_pack_v"] - cell_drop_v, 2)

        fault_metadata = {
            "injected_fault": "HV_CELL_GROUP_DEGRADATION",
            "ground_truth": "HIGH_VOLTAGE_BATTERY_PACK_FAILURE",
            "weak_cell_resistance_ohm": float(degraded_cell_resistance_increase_ohm),
            "capacity_fade_pct": float(capacity_fade_pct),
            "simulated_dtc": "P0A7F (Hybrid Battery Pack Deterioration / Cell Imbalance > 60mV)",
            "hv_hardware_defective": True,
        }
        return out, fault_metadata

    def inject_combined_cold_and_12v(
        self,
        df: pd.DataFrame,
        ambient_c: float = -6.0,
        dip_voltage_v: float = 11.1,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Injects the exact scenario described in the user prompt:

        2-hour drive on a 20 deg F (-6 deg C) morning:
        12V battery drops to 11.1V during key-on wake-up, HV pack has cold impedance
        which normalizes as it warms up to +14 deg C, with cell delta holding at 12 mV.
        """
        df1, meta_cold = self.inject_cold_soak_sag(df, start_ambient_c=ambient_c)
        df2, meta_12v = self.inject_12v_wakeup_brownout(df1, dip_voltage_v=dip_voltage_v)

        combined_meta = {
            "injected_fault": "COLD_WEATHER_12V_AND_COLD_IMPEDANCE",
            "ground_truth": "COLD_WEATHER_12V_BMS_WAKEUP_DROP",
            "start_ambient_c": ambient_c,
            "min_12v_v": dip_voltage_v,
            "simulated_dtc": "P0A1F (Battery Energy Control Module - False Alarm)",
            "hv_hardware_defective": False,
        }
        return df2, combined_meta
