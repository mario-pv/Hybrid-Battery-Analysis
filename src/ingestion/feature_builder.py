"""Physics Feature Calculator & Feature Engineering (Stage 4).

Computes critical electro-chemical and thermodynamic diagnostic signals
not directly output by FORScan or standard OBD readers:
1. Cell Voltage Spread (hv_cell_delta_mv): (V_cell_max - V_cell_min) * 1000
2. Dynamic Pack Resistance (hv_internal_resistance_mohm): Rolling dV/dI during transients
3. Thermal Gradients & Cold-Soak Tracking: (T_pack - T_ambient, T_cabin - T_ambient)
4. Drive State Classification: COLD_START_WAKEUP, IDLE_STOP, REGEN_BRAKING, ACCEL_LOAD, CRUISE.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PhysicsFeatureBuilder:
    """Calculates electro-thermal and operational features for hybrid battery diagnosis."""

    def __init__(
        self,
        dtc_cell_delta_threshold_mv: float = 60.0,
        cold_soak_threshold_c: float = 0.0,
        v_12v_stability_floor_v: float = 11.5,
        baseline_warm_resistance_mohm: float = 120.0,
    ):
        self.dtc_cell_delta_threshold_mv = dtc_cell_delta_threshold_mv
        self.cold_soak_threshold_c = cold_soak_threshold_c
        self.v_12v_stability_floor_v = v_12v_stability_floor_v
        self.baseline_warm_resistance_mohm = baseline_warm_resistance_mohm

    def compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms aligned time-series DataFrame by appending all physical diagnostic features."""
        if df.empty:
            return df.copy()

        out = df.copy()

        # -----------------------------------------------------------------
        # 1. High-Voltage Cell Voltage Spread (Delta V) in mV
        # -----------------------------------------------------------------
        if "hv_cell_v_max" in out.columns and "hv_cell_v_min" in out.columns:
            raw_delta = (out["hv_cell_v_max"] - out["hv_cell_v_min"]) * 1000.0
            out["hv_cell_delta_mv"] = np.clip(raw_delta, 0.0, 5000.0)
            # Rolling smoothed delta to filter single-sample quantization jitter
            out["hv_cell_delta_mv_smooth"] = (
                out["hv_cell_delta_mv"].rolling(window=4, min_periods=1, center=True).mean()
            )
        else:
            out["hv_cell_delta_mv"] = np.nan
            out["hv_cell_delta_mv_smooth"] = np.nan

        # -----------------------------------------------------------------
        # 2. Dynamic Pack Internal Resistance (R_int) in mOhm (dV / dI)
        # -----------------------------------------------------------------
        if "hv_pack_v" in out.columns and "hv_pack_current_a" in out.columns:
            # Look at a 1.0 second window (4 samples at 250ms) for delta V and delta I
            dv = out["hv_pack_v"].diff(periods=4)
            di = out["hv_pack_current_a"].diff(periods=4)

            # Resistance is calculated during significant load transitions (|di| >= 5.0 A)
            valid_transient = di.abs() >= 5.0
            
            raw_resistance_mohm = np.where(
                valid_transient,
                np.abs(dv / di) * 1000.0,
                np.nan
            )

            # Clip within physical reality (30 mOhm to 800 mOhm for 1.1 kWh HEV pack)
            clipped_resistance = np.where(
                (raw_resistance_mohm >= 30.0) & (raw_resistance_mohm <= 800.0),
                raw_resistance_mohm,
                np.nan
            )

            # Forward-fill resistance values during constant cruise / idle to maintain state
            s_res = pd.Series(clipped_resistance, index=out.index)
            # Seed initial resistance estimation if start is idle
            init_val = self.baseline_warm_resistance_mohm
            if "hv_pack_temp_c" in out.columns and pd.notna(out["hv_pack_temp_c"].iloc[0]):
                t_init = out["hv_pack_temp_c"].iloc[0]
                if t_init < 0.0:
                    init_val *= (1.0 + abs(t_init) * 0.12)
            
            s_res = s_res.bfill().ffill().fillna(init_val)
            out["hv_internal_resistance_mohm"] = (
                s_res.rolling(window=8, min_periods=1).median()
            )
            # Power in kW
            out["hv_power_kw"] = (out["hv_pack_v"] * out["hv_pack_current_a"]) / 1000.0
        else:
            out["hv_internal_resistance_mohm"] = np.nan
            out["hv_power_kw"] = np.nan

        # -----------------------------------------------------------------
        # 3. Thermal Gradients & Cold-Soak Modeling
        # -----------------------------------------------------------------
        has_pack_t = "hv_pack_temp_c" in out.columns
        has_amb_t = "ambient_temp_c" in out.columns
        has_cab_t = "cabin_temp_c" in out.columns

        if has_pack_t and has_amb_t:
            out["thermal_delta_c"] = out["hv_pack_temp_c"] - out["ambient_temp_c"]
        else:
            out["thermal_delta_c"] = 0.0

        if has_cab_t and has_amb_t:
            out["cabin_to_ambient_delta_c"] = out["cabin_temp_c"] - out["ambient_temp_c"]
        else:
            out["cabin_to_ambient_delta_c"] = 0.0

        if has_pack_t:
            out["is_cold_soaked"] = out["hv_pack_temp_c"] <= self.cold_soak_threshold_c
        else:
            out["is_cold_soaked"] = False

        # -----------------------------------------------------------------
        # 4. Low-Voltage 12V Bus Health & Brownout Detection
        # -----------------------------------------------------------------
        if "v_12v_battery" in out.columns:
            out["is_12v_brownout_risk"] = out["v_12v_battery"] < self.v_12v_stability_floor_v
            out["v_12v_rolling_min"] = out["v_12v_battery"].rolling(window=8, min_periods=1).min()
        else:
            out["is_12v_brownout_risk"] = False
            out["v_12v_rolling_min"] = np.nan

        # -----------------------------------------------------------------
        # 5. Operational Drive State Classification
        # -----------------------------------------------------------------
        out["drive_phase"] = self._classify_drive_phase(out)

        return out

    def _classify_drive_phase(self, df: pd.DataFrame) -> pd.Series:
        """Classifies each time slice into operational HEV drive modes."""
        phases = pd.Series("CRUISE", index=df.index, dtype=object)

        t_series = df["timestamp_s"] if "timestamp_s" in df.columns else pd.Series(np.arange(len(df)) * 0.25, index=df.index)
        speed = df["vehicle_speed_kmh"] if "vehicle_speed_kmh" in df.columns else pd.Series(0.0, index=df.index)
        current = df["hv_pack_current_a"] if "hv_pack_current_a" in df.columns else pd.Series(0.0, index=df.index)
        v_12v = df["v_12v_battery"] if "v_12v_battery" in df.columns else pd.Series(12.6, index=df.index)
        dcdc_v = df["dcdc_out_v"] if "dcdc_out_v" in df.columns else pd.Series(14.0, index=df.index)

        # Rule 1: Wake up / Cold Start Phase (first 10-15s, or when DCDC not yet active)
        is_startup = (t_series <= 12.0) | ((v_12v < 12.8) & (dcdc_v < 13.0) & (speed <= 2.0))
        phases[is_startup] = "COLD_START_WAKEUP"

        # Rule 2: Idle Stop (stopped, accessory only)
        is_idle = (~is_startup) & (speed <= 1.5) & (current.abs() <= 6.0)
        phases[is_idle] = "IDLE_STOP"

        # Rule 3: Regen Braking (significant negative current charging pack)
        is_regen = (~is_startup) & (current < -6.0) & (speed > 1.5)
        phases[is_regen] = "REGEN_BRAKING"

        # Rule 4: Acceleration Load (significant positive current discharging pack)
        is_accel = (~is_startup) & (current > 18.0)
        phases[is_accel] = "ACCEL_LOAD"

        # Rule 5: Cruise (default for moderate driving)
        is_cruise = (~is_startup) & (~is_idle) & (~is_regen) & (~is_accel)
        phases[is_cruise] = "CRUISE"

        return phases


# Stage 4 naming compatibility
FeatureEngineering = PhysicsFeatureBuilder

