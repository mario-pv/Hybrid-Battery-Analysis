"""Synthetic drive-cycle generator calibrated to the 2022 Ford Escape SE Hybrid.

Simulates multi-module CAN telemetry including electrochemical overpotential,
thermal warmup inertia, engine cycling, regen braking, and CAN timing jitter.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DriveGenerator:
    """Generates realistic Ford Escape Hybrid drive cycle data."""

    def __init__(self, vehicle_profile: Optional[Dict[str, Any]] = None):
        self.profile = vehicle_profile or {}
        hv_limits = self.profile.get("high_voltage_battery", {})
        self.nominal_pack_v = float(hv_limits.get("nominal_voltage_v", 222.0))
        self.nominal_cell_v = float(hv_limits.get("cell_limits", {}).get("nominal_v", 3.70))
        self.cell_count = int(hv_limits.get("cell_count_series", 60))

    def generate_drive(
        self,
        duration_minutes: float = 30.0,
        sample_hz: float = 4.0,  # 250ms nominal
        ambient_temp_c: float = -6.0,  # 20 deg F
        initial_soc_pct: float = 55.0,
        initial_12v_battery_v: float = 12.4,
        add_can_jitter: bool = True,
    ) -> pd.DataFrame:
        """Generates a complete drive cycle DataFrame.

        Parameters:
            duration_minutes: Duration of the drive session.
            sample_hz: Sampling frequency in Hertz (default 4 Hz = 250ms).
            ambient_temp_c: Outside ambient temperature (default -6 deg C).
            initial_soc_pct: Starting battery SOC percentage.
            initial_12v_battery_v: Initial 12V battery open circuit voltage.
            add_can_jitter: Whether to add millisecond CAN timing offsets.

        Returns:
            DataFrame containing multi-module vehicle time-series.
        """
        dt = 1.0 / sample_hz
        total_steps = int(duration_minutes * 60.0 * sample_hz)
        timestamps = np.arange(total_steps) * dt

        if add_can_jitter:
            # Simulate real CAN asynchronous message arrival (jitter +/- 15ms)
            jitter = np.random.uniform(-0.015, 0.015, size=total_steps)
            timestamps = np.maximum(0.0, timestamps + jitter)
            timestamps = np.sort(timestamps)

        # -------------------------------------------------------------
        # 1. Drive Profile Generation (Speed & Acceleration)
        # -------------------------------------------------------------
        speed_kmh = np.zeros(total_steps)
        accel_pct = np.zeros(total_steps)
        brake_active = np.zeros(total_steps, dtype=int)
        engine_rpm = np.zeros(total_steps)

        # Phased profile:
        # 0 - 20s: Key-On, boot, stationary
        # 20 - 180s: Residential EV crawl (0 - 35 km/h)
        # 180 - 600s: City stop-and-go with regenerative braking
        # 600 - 1800s: Highway on-ramp hard accel, cruise at 105 km/h, off-ramp
        for i, t in enumerate(timestamps):
            if t < 15.0:
                speed = 0.0
                accel = 0.0
                brake = 1 if t < 5.0 else 0
            elif t < 120.0:
                # Neighborhood
                cycle_t = (t - 15.0) % 30.0
                if cycle_t < 10.0:
                    speed = cycle_t * 3.5
                    accel = 20.0
                    brake = 0
                elif cycle_t < 22.0:
                    speed = 35.0 + np.sin(t * 0.1) * 2.0
                    accel = 10.0
                    brake = 0
                else:
                    speed = max(0.0, 35.0 - (cycle_t - 22.0) * 4.3)
                    accel = 0.0
                    brake = 1 if speed > 1.0 else 0
            elif t < 600.0:
                # Arterial city driving (0 - 65 km/h)
                cycle_t = (t - 120.0) % 90.0
                if cycle_t < 25.0:
                    speed = cycle_t * 2.6
                    accel = 35.0
                    brake = 0
                elif cycle_t < 65.0:
                    speed = 65.0 + np.sin(t * 0.2) * 3.0
                    accel = 15.0
                    brake = 0
                elif cycle_t < 80.0:
                    speed = max(0.0, 65.0 - (cycle_t - 65.0) * 4.3)
                    accel = 0.0
                    brake = 1
                else:
                    speed = 0.0
                    accel = 0.0
                    brake = 1
            else:
                # Highway cruise & periodic passing
                ramp_t = min(30.0, (t - 600.0))
                base_speed = 65.0 + ramp_t * 1.33  # accelerates to 105 km/h
                speed = base_speed + np.sin(t * 0.03) * 4.0
                accel = 25.0 if ramp_t < 30.0 else (18.0 + np.sin(t * 0.05) * 5.0)
                brake = 0

            speed_kmh[i] = max(0.0, speed)
            accel_pct[i] = max(0.0, accel)
            brake_active[i] = brake

            # Engine RPM: e-CVT Atkinson engine kicks in when power demand or speed > 30 km/h
            if speed > 25.0 or accel > 30.0:
                engine_rpm[i] = 1200.0 + speed * 10.0 + accel * 12.0
            else:
                engine_rpm[i] = 0.0  # EV mode

        # -------------------------------------------------------------
        # 2. Thermal Evolution (Battery warming up over driving)
        # -------------------------------------------------------------
        # Thermal inertia: pack temp warms from ambient_temp towards ~18C due to I^2*R losses
        time_minutes = timestamps / 60.0
        # Exponential approach to ~16 deg C with time constant ~25 mins
        pack_temp_c = ambient_temp_c + (20.0 - ambient_temp_c) * (1.0 - np.exp(-time_minutes / 22.0))
        cabin_temp_c = np.where(timestamps < 30.0, ambient_temp_c, -2.0 + (21.0 - (-2.0)) * (1.0 - np.exp(-time_minutes / 10.0)))

        # -------------------------------------------------------------
        # 3. High-Voltage Pack & Cell Electrochemistry
        # -------------------------------------------------------------
        # Calculate current: positive = discharge (acceleration), negative = regen (braking)
        hv_current_a = np.zeros(total_steps)
        for i in range(total_steps):
            if brake_active[i] == 1 and speed_kmh[i] > 5.0:
                # Strong regen braking up to -45A
                hv_current_a[i] = -min(45.0, speed_kmh[i] * 0.8)
            elif accel_pct[i] > 5.0:
                # Electric motor assist discharge up to 90A
                hv_current_a[i] = accel_pct[i] * 1.6
            elif speed_kmh[i] > 10.0:
                # Gentle sustaining load
                hv_current_a[i] = 8.0 + np.sin(i * 0.05) * 4.0
            else:
                # Idle accessory draw from HV (runs AC/heat via high voltage)
                hv_current_a[i] = 3.0

        # Baseline internal resistance increases at cold temperatures
        # e.g., 115 mOhm at +25C, 350 mOhm at -6C
        r_int_mohm = 115.0 * (1.0 + np.maximum(0.0, (15.0 - pack_temp_c) * 0.08))
        r_int_ohm = r_int_mohm / 1000.0

        # High-voltage pack terminal voltage: V_pack = V_oc - I * R_int
        voc_pack = self.nominal_pack_v + np.sin(timestamps * 0.001) * 3.0
        pack_v = voc_pack - (hv_current_a * r_int_ohm)

        # Individual cell voltages (60 cells in series)
        # Healthy pack: cells are balanced within 10-18 mV
        base_cell_v = pack_v / self.cell_count
        healthy_cell_spread = 0.012  # 12 mV spread
        cell_v_max = base_cell_v + (healthy_cell_spread / 2.0) + np.random.normal(0, 0.001, total_steps)
        cell_v_min = base_cell_v - (healthy_cell_spread / 2.0) - np.random.normal(0, 0.001, total_steps)

        # -------------------------------------------------------------
        # 4. Low-Voltage 12V Battery & DC-DC Converter Operation
        # -------------------------------------------------------------
        # Key-on transient:
        # t < 1.0s: Off / Sleep (12.4V)
        # 1.0s <= t < 3.2s: Key-On, contactors precharging, 12V supplies inrush current -> dips
        # t >= 3.2s: DC-DC converter turns ON -> maintains 14.1 - 14.4V
        v_12v = np.zeros(total_steps)
        dcdc_v = np.zeros(total_steps)
        dcdc_i = np.zeros(total_steps)
        ignition_state = np.zeros(total_steps, dtype=int)
        contactor_state = np.zeros(total_steps, dtype=int)

        for i, t in enumerate(timestamps):
            if t < 1.0:
                ignition_state[i] = 0
                contactor_state[i] = 0
                v_12v[i] = initial_12v_battery_v
                dcdc_v[i] = 0.0
                dcdc_i[i] = 0.0
            elif t < 3.0:
                ignition_state[i] = 2  # RUN / Key-On
                contactor_state[i] = 1  # Precharge
                # Transient wake-up dip
                dip_amount = 0.6 if initial_12v_battery_v >= 12.2 else 1.2
                v_12v[i] = initial_12v_battery_v - dip_amount * (1.0 - (t - 1.0) / 2.0)
                dcdc_v[i] = 0.0
                dcdc_i[i] = 0.0
            else:
                ignition_state[i] = 4  # READY
                contactor_state[i] = 2  # Closed
                dcdc_v[i] = 14.25 + np.sin(t * 0.02) * 0.05
                dcdc_i[i] = 25.0 + np.sin(t * 0.05) * 5.0
                v_12v[i] = dcdc_v[i] - 0.05

        # SOC calculation
        pack_capacity_ah = (1.1 * 1000.0) / self.nominal_pack_v
        soc_pct = initial_soc_pct - (np.cumsum(hv_current_a * dt) / (pack_capacity_ah * 3600.0)) * 100.0
        soc_pct = np.clip(soc_pct, 40.0, 75.0)

        df = pd.DataFrame({
            "timestamp_s": np.round(timestamps, 3),
            "hv_cell_v_max": np.round(cell_v_max, 4),
            "hv_cell_v_min": np.round(cell_v_min, 4),
            "hv_pack_v": np.round(pack_v, 2),
            "hv_pack_current_a": np.round(hv_current_a, 2),
            "hv_pack_temp_c": np.round(pack_temp_c, 2),
            "hv_soc_pct": np.round(soc_pct, 1),
            "hv_contactor_status": contactor_state,
            "ambient_temp_c": np.round(np.full(total_steps, ambient_temp_c), 1),
            "cabin_temp_c": np.round(cabin_temp_c, 1),
            "engine_rpm": np.round(engine_rpm, 1),
            "vehicle_speed_kmh": np.round(speed_kmh, 1),
            "accel_pedal_pct": np.round(accel_pct, 1),
            "brake_active": brake_active,
            "v_12v_battery": np.round(v_12v, 3),
            "ignition_state": ignition_state,
            "dcdc_out_v": np.round(dcdc_v, 2),
            "dcdc_out_current_a": np.round(dcdc_i, 1),
        })

        return df

    def export_forscan_csv(
        self,
        df: pd.DataFrame,
        output_path: Path | str,
        delimiter: str = ";",
        two_line_header: bool = True,
    ) -> Path:
        """Exports DataFrame formatted as a realistic raw FORScan CSV log.

        Uses semicolon delimiter and standard FORScan two-line headers
        (Line 1: PID name, Line 2: units).
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        col_mapping = {
            "timestamp_s": ("Time", "(sec)"),
            "hv_cell_v_max": ("BECM.V_CELL_MAX", "(V)"),
            "hv_cell_v_min": ("BECM.V_CELL_MIN", "(V)"),
            "hv_pack_v": ("BECM.VBAT", "(V)"),
            "hv_pack_current_a": ("BECM.IBAT", "(A)"),
            "hv_pack_temp_c": ("BECM.BAT_TEMP", "(deg C)"),
            "hv_soc_pct": ("BECM.SOC", "(%)"),
            "hv_contactor_status": ("BECM.CONTACTOR_STAT", "()"),
            "ambient_temp_c": ("PCM.AAT", "(deg C)"),
            "cabin_temp_c": ("DATC.CABIN_TEMP", "(deg C)"),
            "engine_rpm": ("PCM.RPM", "(rpm)"),
            "vehicle_speed_kmh": ("PCM.VS", "(km/h)"),
            "accel_pedal_pct": ("PCM.APP", "(%)"),
            "brake_active": ("PCM.BPA", "()"),
            "v_12v_battery": ("BCM.BATT_V", "(V)"),
            "ignition_state": ("BCM.IGN_STATUS", "()"),
            "dcdc_out_v": ("DCDC.OUT_V", "(V)"),
            "dcdc_out_current_a": ("DCDC.OUT_CUR", "(A)"),
        }

        present_cols = [c for c in col_mapping.keys() if c in df.columns]
        headers_line1 = [col_mapping[c][0] for c in present_cols]
        headers_line2 = [col_mapping[c][1] for c in present_cols]

        export_df = df[present_cols].copy()

        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(delimiter.join(headers_line1) + "\n")
            if two_line_header:
                f.write(delimiter.join(headers_line2) + "\n")
            for _, row in export_df.iterrows():
                line = delimiter.join(str(row[c]) for c in present_cols)
                f.write(line + "\n")

        logger.info("Exported FORScan CSV to %s (%d rows)", path, len(df))
        return path

