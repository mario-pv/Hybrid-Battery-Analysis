"""Deterministic rule evaluator for 2022 Ford Escape HEV telemetry.

Applies vehicle-calibrated checks (12V wake-up floor, temperature-scaled HV cell
spread limits, sliding-scale load filtering, and contactor continuity).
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

        hv_limits = self.profile.get("high_voltage_battery", {})
        delta_thresholds = hv_limits.get("cell_delta_mv_thresholds", {})
        self.delta_healthy_mv = delta_thresholds.get("nominal_healthy", 20.0)

        self.steady_state_current_a = 5.0
        self.early_degradation_mv = delta_thresholds.get("fault_code_threshold", 60.0)
        self.critical_fault_mv = delta_thresholds.get("critical_imbalance", 100.0)
        policy = hv_limits.get("severity_policy", {})
        self.steady_state_current_a = float(policy.get("rest_current_a", 5.0))
        self.startup_window_s = float(policy.get("startup_window_s", 15.0))
        self.startup_min_samples = max(3, int(policy.get("startup_min_samples", 3)))
        self.startup_min_duration_s = float(policy.get("startup_min_duration_s", 1.0))
        self.startup_delta_mv = float(policy.get("startup_delta_mv", 60.0))
        self.session_median_delta_mv = float(policy.get("session_median_delta_mv", 100.0))
        self.sliding_scale_mv_per_a = float(policy.get("sliding_scale_mv_per_a", 2.5))
        self.warm_persistence_s = float(policy.get("warm_persistence_s", 10.0))
        self.warm_min_samples = max(5, int(policy.get("warm_min_samples", 5)))
        self.max_evidence_gap_s = float(policy.get("max_evidence_gap_s", 1.5))
        # Ignore brief sliding-scale spikes caused by hard acceleration/braking or polling skew
        self.excess_episode_gap_s = float(policy.get("excess_episode_gap_s", 0.5))
        self.warning_long_episode_s = float(policy.get("warning_long_episode_s", 30.0))
        self.warning_short_episode_s = float(policy.get("warning_short_episode_s", 10.0))
        self.warning_short_episode_count = int(policy.get("warning_short_episode_count", 3))
        # Cold cells show wider spread for the same health, so scale severe limit from 100 mV (>=15C) to 140 mV (<=8C)
        self.cold_severe_delta_mv = float(policy.get("cold_severe_delta_mv", 140.0))
        self.cold_severe_full_temp_c = float(policy.get("cold_severe_full_temp_c", 8.0))
        self.sustained_min_duration_s = float(policy.get("sustained_min_duration_s", 60.0))

        self.delta_fault_mv = self.early_degradation_mv
        self.delta_critical_mv = self.critical_fault_mv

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

    def _warm_persistence(self, timestamps, deltas, qualifying) -> Dict[str, Any]:
        """Find a sustained, majority-high window without filling or bridging gaps.

        A strict majority at/above the limit also guarantees a median at/above
        it. Prefix sums find such a window in linear time, even inside a long
        otherwise nominal run. Duplicate observations never add sample weight.
        """
        empty = {"met": False, "duration_s": 0.0, "sample_count": 0,
                 "median_delta_mv": None, "above_threshold_fraction": 0.0,
                 "start_timestamp_s": None, "end_timestamp_s": None}
        samples = pd.DataFrame({"time": np.asarray(timestamps),
                                "delta": np.asarray(deltas),
                                "qualifying": np.asarray(qualifying)})
        runs, run = [], []
        # Keep input order: a clock reset or a nonqualifying row breaks a run.
        groups = samples["time"].ne(samples["time"].shift()).cumsum()
        for _, rows in samples.groupby(groups, sort=False):
            time = rows["time"].iloc[0]
            valid = (np.isfinite(time) and rows["qualifying"].all()
                     and np.isfinite(rows["delta"]).all())
            if not valid:
                if run:
                    runs.append(run)
                    run = []
                continue
            if run and not 0 < time - run[-1][0] <= self.max_evidence_gap_s:
                runs.append(run)
                run = []
            run.append((float(time), float(rows["delta"].median())))
        if run:
            runs.append(run)

        best = empty
        for run in runs:
            times, values = np.asarray(run).T
            above = values >= self.critical_fault_mv
            prefix = np.r_[0, np.cumsum(np.where(above, 1, -1))]
            eligible = 0
            min_start = None
            chosen = None
            for end in range(len(run)):
                while (eligible <= end - self.warm_min_samples + 1
                       and times[end] - times[eligible] >= self.warm_persistence_s):
                    if min_start is None or prefix[eligible] < prefix[min_start]:
                        min_start = eligible
                    eligible += 1
                if min_start is not None and prefix[end + 1] > prefix[min_start]:
                    chosen = (min_start, end + 1)
                    break
            start, stop = chosen if chosen is not None else (0, len(run))
            evidence = {
                "met": chosen is not None,
                "duration_s": float(times[stop - 1] - times[start]),
                "sample_count": int(stop - start),
                "median_delta_mv": float(np.median(values[start:stop])),
                "above_threshold_fraction": float(above[start:stop].mean()),
                "start_timestamp_s": float(times[start]),
                "end_timestamp_s": float(times[stop - 1]),
            }
            if evidence["met"]:
                return evidence
            if (evidence["duration_s"], evidence["sample_count"]) > (best["duration_s"], best["sample_count"]):
                best = evidence
        return best

    def severe_threshold_mv(self, pack_temp_c: Optional[float]) -> float:
        """Temperature-scaled severe spread limit (100 mV warm -> 140 mV cold)."""
        warm_mv, cold_mv = self.session_median_delta_mv, self.cold_severe_delta_mv
        warm_c, cold_c = self.optimal_temp_min_c, self.cold_severe_full_temp_c
        if pack_temp_c is None or not np.isfinite(pack_temp_c) or pack_temp_c >= warm_c:
            return warm_mv
        if pack_temp_c <= cold_c or warm_c <= cold_c:
            return cold_mv
        frac = (warm_c - pack_temp_c) / (warm_c - cold_c)
        return float(warm_mv + frac * (cold_mv - warm_mv))

    def _excess_episodes(self, times: pd.Series, excess: pd.Series) -> List[float]:
        """Durations (s) of continuous runs where spread exceeds the sliding scale.

        A run ends when the excess stops for longer than ``excess_episode_gap_s``.
        """
        frame = pd.DataFrame({"t": times, "m": excess}).dropna(subset=["t"])
        durations, start, last = [], None, None
        for t, m in zip(frame["t"].to_numpy(float), frame["m"].to_numpy(bool)):
            if not m:
                continue
            if start is None:
                start = t
            elif not 0 <= t - last <= self.excess_episode_gap_s:
                durations.append(last - start)
                start = t
            last = t
        if start is not None:
            durations.append(last - start)
        return sorted((float(d) for d in durations), reverse=True)

    @staticmethod
    def _numeric(df: pd.DataFrame, *names: str) -> pd.Series:
        """Resolve an observed numeric signal; never invent missing measurements."""
        for name in names:
            if name in df.columns:
                values = pd.to_numeric(df[name], errors="coerce").astype(float)
                values = values.where(np.isfinite(values))
                if values.notna().any():
                    return values
        return pd.Series(np.nan, index=df.index, dtype=float)

    def _evaluate_hv(self, df, rule_flags, findings) -> Dict[str, Any]:
        # Positional alignment avoids duplicate/nonconsecutive input index issues.
        df = df.reset_index(drop=True)
        delta = self._numeric(df, "hv_cell_delta_mv")
        if not delta.notna().any():
            delta = self._numeric(df, "hv_cell_delta_v", "HEV_BAT_VAR_V", "BECM.HEV_BAT_VAR_V") * 1000.0
        if not delta.notna().any():
            delta = (self._numeric(df, "hv_cell_v_max") - self._numeric(df, "hv_cell_v_min")) * 1000.0
        delta = delta.where(delta >= 0)
        current = self._numeric(df, "hv_pack_current_a", "BAT_CURRENT", "BAT_CURRENT(A)",
                                "IBAT", "BECM.IBAT", "BECM.BAT_CURRENT", "BCM.BAT_CURRENT")
        temp = self._numeric(df, "hv_pack_temp_c", "H_BATT_TEMP", "BAT_TEMP")
        rpm = self._numeric(df, "engine_rpm", "RPM", "RPM(1/min)", "PCM.RPM", "ENGINE_RPM")
        ambient = self._numeric(df, "ambient_temp_c")
        # Explicit provenance takes precedence even if entirely missing: a
        # resampling grid is not evidence that a new measurement was observed.
        time_name = "observed_timestamp_s" if "observed_timestamp_s" in df else (
            "timestamp_s" if "timestamp_s" in df else "time_s")
        times = self._numeric(df, time_name)
        valid_delta = delta.dropna()
        rest = current.abs() <= self.steady_state_current_a
        warm = rest & (temp >= self.optimal_temp_min_c) & delta.notna()
        missing = []
        for name, signal in (("cell_delta", delta), ("current", current),
                             ("temperature", temp), ("engine_rpm", rpm), ("timestamp", times)):
            if not signal.notna().any():
                missing.append(f"missing_{name}")
            elif signal.isna().any():
                missing.append(f"incomplete_{name}")

        def statistic(values, operation):
            values = values.dropna()
            return float(getattr(values, operation)()) if not values.empty else None

        # One vote per observed timestamp, not per resampled frame.
        observed = pd.DataFrame({"time": times, "delta": delta})
        session = observed.dropna().groupby("time", sort=False)["delta"].median()
        session_median = statistic(session if not session.empty else valid_delta, "median")
        first_time = float(times.dropna().iloc[0]) if times.notna().any() else None
        startup_mask = (times - first_time).between(0, self.startup_window_s) if first_time is not None else pd.Series(False, index=df.index)
        startup_mask &= rest & rpm.eq(0) & delta.notna()
        startup = observed.loc[startup_mask].groupby("time", sort=False)["delta"].median()
        startup_median = statistic(startup, "median")
        startup_duration = float(startup.index.max() - startup.index.min()) if len(startup) else 0.0
        enough_startup = len(startup) >= self.startup_min_samples and startup_duration >= self.startup_min_duration_s
        pack_temp_median = statistic(temp, "median")
        severe_mv = self.severe_threshold_mv(pack_temp_median)
        observed_times = session.index.to_numpy(float) if not session.empty else np.array([])
        session_duration = float(np.nanmax(observed_times) - np.nanmin(observed_times)) if observed_times.size else 0.0
        condition_a = bool(enough_startup and startup_median is not None
                           and startup_median >= self.startup_delta_mv
                           and session_median is not None and session_median >= severe_mv)
        # Condition C requires a sustained run of observed severe measurements;
        # elapsed time between sparse endpoints is not evidence of coverage.
        c_frame = pd.DataFrame({"time": times, "delta": delta}).dropna()
        c_observed = c_frame.groupby("time", sort=False)["delta"].median()
        c_times = c_observed.index.to_numpy(float)
        c_values = c_observed.to_numpy(float)
        c_start = c_last = None
        condition_c = False
        c_duration = 0.0
        c_sample_count = 0
        for pos, (time, value) in enumerate(zip(c_times, c_values)):
            contiguous = (c_last is not None and 0 < time - c_times[c_last] <= self.max_evidence_gap_s)
            if value < severe_mv or (c_start is not None and not contiguous):
                c_start = None
            if value >= severe_mv:
                if c_start is None:
                    c_start = pos
                c_duration = float(time - c_times[c_start])
                c_sample_count = pos - c_start + 1
                if c_duration >= self.sustained_min_duration_s:
                    condition_c = True
                    break
            c_last = pos
        startup_evidence = {
            "met": condition_a, "duration_s": startup_duration, "sample_count": int(len(startup)),
            "median_delta_mv": startup_median,
            "start_timestamp_s": float(startup.index.min()) if len(startup) else None,
            "end_timestamp_s": float(startup.index.max()) if len(startup) else None,
        }
        warm_evidence = self._warm_persistence(times, delta, warm)
        condition_b = warm_evidence["met"]
        if not enough_startup:
            missing.append("insufficient_engine_off_rest_startup_evidence")
        if warm_evidence["duration_s"] < self.warm_persistence_s or warm_evidence["sample_count"] < self.warm_min_samples:
            missing.append("insufficient_continuous_warm_rest_evidence")
        info = {
            "status": "INSUFFICIENT_DATA",
            "max_cell_delta_mv": statistic(valid_delta, "max"),
            "avg_cell_delta_mv": statistic(valid_delta, "mean"),
            "steady_state_max_delta_mv": statistic(delta[rest], "max"),
            "dynamic_max_delta_mv": statistic(delta[current.abs() > self.steady_state_current_a], "max"),
            "max_warm_steady_delta_mv": statistic(delta[warm], "max"),
            "initial_pack_temp_c": float(temp.dropna().iloc[0]) if temp.notna().any() else None,
            "final_pack_temp_c": float(temp.dropna().iloc[-1]) if temp.notna().any() else None,
            "ambient_temp_c": statistic(ambient, "mean"),
            # Compatibility name now denotes the robust startup statistic.
            "initial_startup_delta_mv": startup_median,
            "session_median_delta_mv": session_median,
            "severe_condition_a": condition_a, "severe_condition_b": condition_b,
            "severe_condition_c": condition_c,
            "pack_temp_median_c": pack_temp_median,
            "severe_threshold_mv": severe_mv,
            "session_duration_s": session_duration,
            "startup_evidence": startup_evidence, "warm_steady_evidence": warm_evidence,
            "missing_evidence_reasons": missing,
            "severity_thresholds": {
                "startup_window_s": self.startup_window_s,
                "startup_min_samples": self.startup_min_samples,
                "startup_min_duration_s": self.startup_min_duration_s,
                "startup_delta_mv": self.startup_delta_mv,
                "session_median_delta_mv": self.session_median_delta_mv,
                "rest_current_a": self.steady_state_current_a,
                "warm_min_temp_c": self.optimal_temp_min_c,
                "warm_persistence_s": self.warm_persistence_s,
                "warm_min_samples": self.warm_min_samples,
                "warm_median_delta_mv": self.critical_fault_mv,
                "warm_above_threshold_fraction_exclusive": 0.5,
                "max_evidence_gap_s": self.max_evidence_gap_s,
                "minor_base_delta_mv": self.early_degradation_mv,
                "sliding_scale_mv_per_a": self.sliding_scale_mv_per_a,
                "cold_severe_delta_mv": self.cold_severe_delta_mv,
                "cold_severe_full_temp_c": self.cold_severe_full_temp_c,
                "sustained_min_duration_s": self.sustained_min_duration_s,
                "warning_long_episode_s": self.warning_long_episode_s,
                "warning_short_episode_s": self.warning_short_episode_s,
                "warning_short_episode_count": self.warning_short_episode_count,
            },
            "details": "Insufficient observed HV data to assess cell-spread severity.",
        }
        if valid_delta.empty:
            return info

        allowed_delta = self.early_degradation_mv + current.abs() * self.sliding_scale_mv_per_a
        # A sample is "in excess" when it beats the sliding scale, or when current
        # is unknown and the spread is above the 60 mV base. Only sustained excess
        # counts: one long episode, or several medium ones. Isolated spikes from
        # fast acceleration/braking (or delta/current polling skew) are ignored.
        over_scale = (delta > allowed_delta) | (current.isna() & (delta > self.early_degradation_mv))
        grid_time = self._numeric(df, "timestamp_s") if "timestamp_s" in df else times
        episodes = self._excess_episodes(grid_time, over_scale.fillna(False))
        long_episode = bool(episodes and episodes[0] >= self.warning_long_episode_s)
        medium_count = sum(d >= self.warning_short_episode_s for d in episodes)
        repeated_episodes = medium_count >= self.warning_short_episode_count
        known_minor = long_episode or repeated_episodes
        unknown_current_high = bool((current.isna() & (delta > self.early_degradation_mv)).any())
        info["excess_episodes"] = {
            "count": len(episodes), "longest_s": episodes[0] if episodes else 0.0,
            "medium_count": int(medium_count), "long_met": long_episode,
            "repeated_met": repeated_episodes,
        }
        # Typical-gap check: a spread that stays high for most of the drive is a
        # probable minor imbalance even if every load spike is under the sliding scale.
        # Short acceleration/regen spikes barely move the per-timestamp median.
        typical_high = bool(session_median is not None and session_median > self.early_degradation_mv)
        has_critical = condition_a or condition_b or condition_c
        has_minor = (known_minor or typical_high) and not has_critical
        rule_flags["has_hv_critical_cell_failure"] = has_critical
        rule_flags["has_hv_early_degradation"] = has_minor
        rule_flags["has_hv_cell_imbalance"] = has_critical or has_minor
        if has_critical:
            info["status"] = "CRITICAL_CELL_FAILURE"
            if condition_a:
                info["details"] = (
                    f"Severe policy condition A (Engine-Off Imbalance): observed RPM=0 and rest-current "
                    f"startup median {startup_median:.1f} mV across {len(startup)} observations "
                    f"spanning {startup_duration:.1f} s; session median {session_median:.1f} mV "
                    f"(limit {severe_mv:.0f} mV at pack {pack_temp_median if pack_temp_median is not None else float('nan'):.0f} C). "
                )
            elif condition_b:
                info["details"] = (
                    f"Severe policy condition B (Warm-Pack Steady-State Imbalance): warm, steady-state "
                    f"median {warm_evidence['median_delta_mv']:.1f} mV across "
                    f"{warm_evidence['sample_count']} observations spanning {warm_evidence['duration_s']:.1f} s; "
                    f"a majority meet the {self.critical_fault_mv:.1f} mV threshold. "
                )
            else:
                info["details"] = (
                    f"Severe policy condition C (Sustained Drive Imbalance): typical (median) spread "
                    f"{session_median:.1f} mV across {session_duration:.0f} s of driving meets the "
                    f"temperature-scaled limit of {severe_mv:.0f} mV (median pack temp "
                    f"{pack_temp_median if pack_temp_median is not None else float('nan'):.0f} C). "
                )
            info["details"] += "This is evidence of persistent imbalance, not proof of a specific physical defect; confirm with service testing."
            info["summary"] = (f"Severe cell imbalance: typical gap {session_median:.0f} mV, "
                               f"peak {info['max_cell_delta_mv']:.0f} mV. Have the battery tested.")
            findings.append({"subsystem": "HV_BECM", "severity": "CRITICAL",
                             "code": "RULE_HV_CELL_IMBALANCE_CRITICAL", "message": info["details"]})
        elif has_minor:
            info["status"] = "EARLY_DEGRADATION"
            info["details"] = "Early Degradation / Minor Imbalance alert: "
            if typical_high:
                info["details"] += (
                    f"typical (median) cell spread {session_median:.1f} mV stayed above "
                    f"{self.early_degradation_mv:g} mV across the drive. "
                )
            if known_minor:
                info["details"] += (
                    f"cell spread stayed above the sliding scale "
                    f"{self.early_degradation_mv:g} mV + {self.sliding_scale_mv_per_a:g} mV/A * |current| "
                    f"(longest episode {episodes[0]:.0f} s; {medium_count} episodes >= "
                    f"{self.warning_short_episode_s:g} s). "
                )
            if unknown_current_high:
                info["details"] += "Some elevated spread has missing current evidence; load normalization is unavailable there. "
            info["details"] += "No severe condition (A, B or C) is established; this alert does not confirm cell wear."
            info["summary"] = (f"Probable minor imbalance: typical gap {session_median:.0f} mV, "
                               f"peak {info['max_cell_delta_mv']:.0f} mV.")
            findings.append({"subsystem": "HV_BECM", "severity": "WARNING",
                             "code": "RULE_HV_CELL_EARLY_DEGRADATION", "message": info["details"]})
        elif current[delta.notna()].isna().any():
            info["details"] = "Observed cell spread is low, but current evidence is incomplete; HV assessment is limited."
        else:
            info["status"] = "HEALTHY_NOMINAL"
            info["summary"] = (f"Cells balanced: typical gap {session_median:.0f} mV, "
                               f"peak {info['max_cell_delta_mv']:.0f} mV.")
            info["details"] = "Observed cell spread is within the load-adjusted policy limits; no HV imbalance alert."
            if (info["dynamic_max_delta_mv"] or 0.0) > self.early_degradation_mv:
                info["details"] += " Dynamic load filter prevented false positive."
            if (info["initial_pack_temp_c"] is not None and info["initial_pack_temp_c"] <= self.cold_soak_c
                    and info["final_pack_temp_c"] >= self.optimal_temp_min_c):
                rule_flags["has_normal_cold_impedance"] = True
                info["status"] = "HEALTHY_COLD_RECOVERED"
                info["details"] += " Pack warmed from cold conditions with no cell-spread alert."
        return info

    def evaluate(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Runs all deterministic safety and diagnostic checks across the drive session."""
        findings = []
        rule_flags = {
            "has_12v_startup_dip": False,
            "has_12v_critical_brownout": False,
            "has_hv_cell_imbalance": False,
            "has_hv_critical_cell_failure": False,
            "has_hv_early_degradation": False,
            "has_normal_cold_impedance": False,
            "has_persistent_high_impedance": False,
            "has_contactor_drop": False,
        }

        # Check 12V wake-up bus stability during key-on boot
        v_12v_info = {"status": "UNKNOWN", "min_voltage": None, "startup_dip_v": None,
                       "details": "12V startup voltage was not observed; no startup verdict is available."}
        if "v_12v_battery" in df.columns:
            voltage = pd.to_numeric(df["v_12v_battery"], errors="coerce").astype(float)
            voltage = voltage.where(np.isfinite(voltage))
            if voltage.notna().any():
                v_12v_info["min_voltage"] = round(float(voltage.min()), 2)
                if "timestamp_s" in df.columns:
                    t_col = pd.to_numeric(df["timestamp_s"], errors="coerce").astype(float)
                    t_col = t_col.where(np.isfinite(t_col))
                else:
                    t_col = pd.Series(np.arange(len(df)) * 0.25, index=df.index, dtype=float)
                origin = t_col.dropna().iloc[0] if t_col.notna().any() else None
                startup_mask = ((t_col - origin).between(0, self.startup_window_s)
                                if origin is not None else pd.Series(False, index=df.index))
                startup_12v_series = voltage.loc[startup_mask].dropna()
                if not startup_12v_series.empty:
                    startup_min = float(startup_12v_series.min())
                    v_12v_info["startup_dip_v"] = round(startup_min, 2)
                else:
                    startup_min = None

            else:
                startup_min = None
        else:
            startup_min = None

        if startup_min is not None:

            if startup_min < self.v_12v_critical_v:
                rule_flags["has_12v_critical_brownout"] = True
                rule_flags["has_12v_startup_dip"] = True
                v_12v_info["status"] = "CRITICAL_BROWNOUT"
                v_12v_info["summary"] = f"Severe 12V drop to {startup_min:.1f} V at startup. Test the 12V battery."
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
                v_12v_info["summary"] = f"12V dipped to {startup_min:.1f} V at startup (below {self.v_12v_floor_v:.1f} V)."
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
                v_12v_info["summary"] = f"12V steady (lowest {startup_min:.1f} V)."

        hv_pack_info = self._evaluate_hv(df, rule_flags, findings)

        # Check contactor continuity while moving
        speed_series = df["vehicle_speed_kmh"].fillna(0.0) if "vehicle_speed_kmh" in df.columns else pd.Series(0.0, index=df.index)
        if "hv_contactor_status" in df.columns:
            bad_disconnect = df[(df["hv_contactor_status"] == 0) & (speed_series > 10.0)]
            if not bad_disconnect.empty:
                rule_flags["has_contactor_drop"] = True
                findings.append({
                    "subsystem": "HVIL_CONTACTOR",
                    "severity": "CRITICAL",
                    "code": "RULE_CONTACTOR_DROP_UNDER_MOTION",
                    "message": f"High-Voltage contactors dropped open while vehicle was in motion ({len(bad_disconnect)} frames).",
                })
        elif "powerpack_state" in df.columns:
            pp_not_avail = df["powerpack_state"].astype(str).str.contains("Power Pack NOT Available", case=False, na=False)
            bad_disconnect = df[pp_not_avail & (speed_series > 10.0)]
            if not bad_disconnect.empty:
                rule_flags["has_contactor_drop"] = True
                findings.append({
                    "subsystem": "HVIL_CONTACTOR",
                    "severity": "CRITICAL",
                    "code": "RULE_CONTACTOR_DROP_UNDER_MOTION",
                    "message": f"Power Pack reported NOT Available while vehicle was in motion ({len(bad_disconnect)} frames).",
                })

        return {
            "v_12v_system": v_12v_info,
            "hv_battery_pack": hv_pack_info,
            "rule_flags": rule_flags,
            "findings": findings,
        }
