"""Time-Grid Aligner & Resampler (Stage 3).

Resamples staggered millisecond CAN module updates onto a uniform 250 ms (4 Hz)
clock grid using bounded forward-filling (up to 1.5 seconds) so that every single
timestamp row has an aligned, complete set of readings across all 4 core modules.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TimeGridAligner:
    """Aligns multi-module vehicle time-series to a uniform clock grid."""

    def __init__(
        self,
        grid_step_s: float = 0.250,  # 250 ms (4 Hz)
        max_ffill_seconds: float = 1.5,  # Maximum forward-fill duration
    ):
        self.grid_step_s = grid_step_s
        self.max_ffill_seconds = max_ffill_seconds
        self.ffill_limit = int(np.round(max_ffill_seconds / grid_step_s))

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

        # Sort and drop exact duplicate timestamps
        work_df = df.sort_values(time_col).drop_duplicates(subset=[time_col]).copy()

        # Build target uniform grid
        t_min = np.floor(work_df[time_col].min() / self.grid_step_s) * self.grid_step_s
        t_max = np.ceil(work_df[time_col].max() / self.grid_step_s) * self.grid_step_s
        
        # Target grid points
        num_steps = int(np.round((t_max - t_min) / self.grid_step_s)) + 1
        target_grid = np.linspace(t_min, t_max, num_steps)
        target_grid = np.round(target_grid, 3)

        # Merge onto grid using merge_asof or reindex
        # Map original timestamps to nearest grid slot or merge
        grid_df = pd.DataFrame({time_col: target_grid})

        # Use merge_asof with backward tolerance to attach the closest recent measurement
        # within max_ffill_seconds
        merged = pd.merge_asof(
            grid_df,
            work_df,
            on=time_col,
            direction="backward",
            tolerance=self.max_ffill_seconds,
        )

        # For any remaining minor gaps within the limit, apply bounded forward fill
        feature_cols = [c for c in merged.columns if c != time_col]
        merged[feature_cols] = merged[feature_cols].ffill(limit=self.ffill_limit)

        logger.debug(
            "Aligned %d raw rows into %d uniform grid rows (step=%.3fs, ffill_limit=%d)",
            len(df),
            len(merged),
            self.grid_step_s,
            self.ffill_limit,
        )

        return merged


# Stage 3 naming compatibility
Resampler = TimeGridAligner

