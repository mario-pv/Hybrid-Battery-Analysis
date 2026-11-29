"""Time-grid aligner and resampler.

Resamples asynchronous CAN module updates onto a uniform 250 ms (4 Hz) grid
with a strict bounded forward-fill (default 1.0s, capped at 1.5s) so USB polling
gaps don't stretch transient current spikes.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TimeGridAligner:
    """Aligns multi-module vehicle time-series to a uniform clock grid with strict forward-fill bounds."""

    def __init__(
        self,
        grid_step_s: float = 0.250,
        max_ffill_seconds: float = 1.0,
        max_forward_fill_seconds: Optional[float] = None,
    ):
        if max_forward_fill_seconds is not None:
            max_ffill_seconds = max_forward_fill_seconds
        # Cap forward-fill at 1.5s so OBD polling stutters don't turn brief current spikes into sustained loads
        self.grid_step_s = grid_step_s
        self.max_ffill_seconds = min(1.5, float(max_ffill_seconds))
        self.max_forward_fill_seconds = self.max_ffill_seconds
        self.ffill_limit = int(np.round(self.max_ffill_seconds / grid_step_s))

    def align(self, df: pd.DataFrame, time_col: str = "timestamp_s") -> pd.DataFrame:
        """Resamples and aligns the input DataFrame onto the uniform time grid.

        Parameters:
            df: Input DataFrame with arbitrary or staggered timestamps.
            time_col: Name of the timestamp column in seconds.

        Returns:
            Uniformly resampled DataFrame with a continuous grid of timestamps.
        """
        if df.empty:
            return df.copy()

        if time_col not in df.columns:
            raise KeyError(f"Timestamp column '{time_col}' missing from DataFrame")

        # Deduplicate per PID below: modules can update complementary columns
        # at the exact same timestamp without either observation being redundant.
        work_df = df.sort_values(time_col, kind="stable").copy()
        work_df[time_col] = pd.to_numeric(work_df[time_col], errors="raise").astype(float)
        if not np.isfinite(work_df[time_col]).all():
            raise ValueError("Timestamps must be finite")

        t_min = np.floor(work_df[time_col].min() / self.grid_step_s) * self.grid_step_s
        t_max = np.ceil(work_df[time_col].max() / self.grid_step_s) * self.grid_step_s

        num_steps = int(np.round((t_max - t_min) / self.grid_step_s)) + 1
        target_grid = np.linspace(t_min, t_max, num_steps)
        target_grid = np.round(target_grid, 3)

        aligned = pd.DataFrame({time_col: target_grid})

        # Align each PID independently so a dropout in one module doesn't mask fresh frames from others
        source_suffix = "_source_timestamp_s"
        feature_cols = [c for c in work_df.columns if c != time_col and not c.endswith(source_suffix)]
        for c in feature_cols:
            source_col = c + source_suffix
            cols = [time_col, c] + ([source_col] if source_col in work_df.columns else [])
            col_series = work_df[cols].dropna(subset=[c]).copy()
            if source_col not in col_series.columns:
                col_series[source_col] = col_series[time_col]
            col_series = col_series.drop_duplicates(subset=[time_col], keep="last")
            if col_series.empty:
                aligned[c] = np.nan
                aligned[source_col] = np.nan
                continue

            # Keep the original observation timestamp alongside every held PID.
            # Re-aligning a frame must not make old held readings look fresh.
            m = pd.merge_asof(
                aligned[[time_col]],
                col_series,
                on=time_col,
                direction="backward",
                tolerance=self.max_forward_fill_seconds,
            )
            age = m[time_col] - m[source_col]
            valid_age = age.between(0.0, self.max_forward_fill_seconds)
            aligned[c] = m[c].where(valid_age)
            aligned[source_col] = m[source_col].where(valid_age & m[c].notna())

        logger.debug(
            "Aligned %d raw rows into %d uniform grid rows (step=%.3fs, max_ffill=%.2fs)",
            len(df),
            len(aligned),
            self.grid_step_s,
            self.max_forward_fill_seconds,
        )

        return aligned


Resampler = TimeGridAligner

