"""Electro-thermal physics feature builder.

Computes cell voltage spread (mV), transient internal resistance (mOhm),
thermal gradients, and operational drive phase labels.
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

        # Prefer fresh raw cell voltage measurements over stored derived columns
        delta = pd.Series(np.nan, index=out.index, dtype=float)
        source_ts = pd.Series(np.nan, index=out.index, dtype=float)

        raw_candidates = []
        if "hv_cell_v_max" in out.columns and "hv_cell_v_min" in out.columns:
            pair_diff = (out["hv_cell_v_max"] - out["hv_cell_v_min"]) * 1000.0
            ts_max = out.get("hv_cell_v_max_source_timestamp_s", out.get("timestamp_s"))
            ts_min = out.get("hv_cell_v_min_source_timestamp_s", out.get("timestamp_s"))
            raw_candidates.append((pair_diff, ts_max.where(ts_max == ts_min, np.nan) if ts_max is not None and ts_min is not None else None))
        if "hv_cell_delta_v" in out.columns:
            direct_v = out["hv_cell_delta_v"] * 1000.0
            raw_candidates.append((direct_v, out.get("hv_cell_delta_v_source_timestamp_s", out.get("timestamp_s"))))

        has_raw_delta_inputs = bool(raw_candidates)
        # If raw inputs are logged anywhere in the frame (e.g. max/min columns with NaNs),
        # or avg/min are logged, an existing hv_cell_delta_mv is legacy derived state, not a direct PID.
        has_other_cell_signals = has_raw_delta_inputs or ("hv_cell_v_avg" in out.columns and "hv_cell_v_min" in out.columns)
        candidates = list(raw_candidates)

        # Direct millivolts retained only as a fallback when no other cell voltage PID is logged
        if "hv_cell_delta_mv" in out.columns and not has_other_cell_signals:
            candidates.append((out["hv_cell_delta_mv"], out.get("hv_cell_delta_mv_source_timestamp_s", out.get("timestamp_s"))))

        for series, ts in candidates:
            valid = np.isfinite(series) & series.between(0.0, 5000.0)
            fill_mask = delta.isna() & valid
            delta = delta.where(~fill_mask, series)
            if ts is not None:
                source_ts = source_ts.where(~fill_mask, ts)

        # Average-minus-minimum does not establish maximum-minus-minimum.
        out["hv_cell_delta_mv"] = delta
        if source_ts.notna().any():
            out["hv_cell_delta_mv_source_timestamp_s"] = source_ts
        out["hv_cell_delta_mv_smooth"] = (
            delta.rolling(window=4, min_periods=1).mean().where(delta.notna())
        )

        # Estimate pack internal resistance (dV/dI) across 1s load steps (|dI| >= 5 A)
        if "hv_pack_v" in out.columns and "hv_pack_current_a" in out.columns:
            dv = out["hv_pack_v"].diff(periods=4)
            di = out["hv_pack_current_a"].diff(periods=4)

            valid_transient = di.abs() >= 5.0
            finite_pair = np.isfinite(out["hv_pack_v"]) & np.isfinite(out["hv_pack_current_a"])
            valid_transient &= finite_pair.rolling(window=5, min_periods=5).sum().eq(5)
            if "timestamp_s" in out.columns:
                steps = out["timestamp_s"].diff()
                valid_transient &= steps.rolling(4, min_periods=4).min().gt(0)
                valid_transient &= out["timestamp_s"].diff(4).le(1.0 + 1e-9)

            dv = out["hv_pack_v"].diff(periods=4)
            di = out["hv_pack_current_a"].diff(periods=4)

            valid_transient = di.abs() >= 5.0
            finite_pair = np.isfinite(out["hv_pack_v"]) & np.isfinite(out["hv_pack_current_a"])
            valid_transient &= finite_pair.rolling(window=5, min_periods=5).sum().eq(5)
            if "timestamp_s" in out.columns:
                steps = out["timestamp_s"].diff()
                valid_transient &= steps.rolling(4, min_periods=4).min().gt(0)
                valid_transient &= out["timestamp_s"].diff(4).le(1.0 + 1e-9)

            # Skip estimates where the endpoint current was forward-filled rather than freshly observed
            if "hv_pack_current_a_source_timestamp_s" in out.columns:
                endpoint_fresh = out["hv_pack_current_a_source_timestamp_s"].eq(out["timestamp_s"])
                valid_transient &= endpoint_fresh

            raw_resistance_mohm = (dv / di.where(valid_transient)).abs() * 1000.0

            # Bound within physically plausible limits (30–800 mOhm for the 1.1 kWh pack)
            clipped_resistance = np.where(
                (raw_resistance_mohm >= 30.0) & (raw_resistance_mohm <= 800.0),
                raw_resistance_mohm,
                np.nan,
            )

            # Leave non-transient rows as NaN rather than stretching or backfilling estimates
            s_res = pd.Series(clipped_resistance, index=out.index)
            out["hv_internal_resistance_mohm"] = s_res
            out["hv_power_kw"] = (out["hv_pack_v"] * out["hv_pack_current_a"]) / 1000.0
        else:
            out["hv_internal_resistance_mohm"] = np.nan
            out["hv_power_kw"] = np.nan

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

        if "v_12v_battery" in out.columns:
            out["is_12v_brownout_risk"] = out["v_12v_battery"] < self.v_12v_stability_floor_v
            out["v_12v_rolling_min"] = out["v_12v_battery"].rolling(window=8, min_periods=1).min()
        else:
            out["is_12v_brownout_risk"] = False
            out["v_12v_rolling_min"] = np.nan

        out["drive_phase"] = self._classify_drive_phase(out)

        return out

    def _classify_drive_phase(self, df: pd.DataFrame) -> pd.Series:
        """Classifies each time slice into operational HEV drive modes."""
        phases = pd.Series("CRUISE", index=df.index, dtype=object)

        t_series = df["timestamp_s"] if "timestamp_s" in df.columns else pd.Series(np.arange(len(df)) * 0.25, index=df.index)
        speed = df["vehicle_speed_kmh"].fillna(0.0) if "vehicle_speed_kmh" in df.columns else pd.Series(0.0, index=df.index)
        current = df["hv_pack_current_a"].fillna(0.0) if "hv_pack_current_a" in df.columns else pd.Series(0.0, index=df.index)
        v_12v = df["v_12v_battery"].fillna(12.6) if "v_12v_battery" in df.columns else pd.Series(12.6, index=df.index)
        dcdc_v = df["dcdc_out_v"].fillna(14.0) if "dcdc_out_v" in df.columns else pd.Series(14.0, index=df.index)

        is_startup = (t_series <= 12.0) | ((v_12v < 12.8) & (dcdc_v < 13.0) & (speed <= 2.0))
        if "dcdc_enable_stat" in df.columns:
            is_startup = is_startup | (df["dcdc_enable_stat"].astype(str).str.lower() == "disable")
        if "powerpack_state" in df.columns:
            pp = df["powerpack_state"].astype(str).str.lower()
            is_startup = is_startup | pp.str.contains("koeo|crank", regex=True, na=False)
        phases[is_startup] = "COLD_START_WAKEUP"

        is_idle = (~is_startup) & (speed <= 1.5) & (current.abs() <= 6.0)
        phases[is_idle] = "IDLE_STOP"

        is_regen = (~is_startup) & (current < -6.0) & (speed > 1.5)
        phases[is_regen] = "REGEN_BRAKING"

        is_accel = (~is_startup) & (current > 18.0)
        phases[is_accel] = "ACCEL_LOAD"

        is_cruise = (~is_startup) & (~is_idle) & (~is_regen) & (~is_accel)
        phases[is_cruise] = "CRUISE"

        return phases


FeatureEngineering = PhysicsFeatureBuilder
