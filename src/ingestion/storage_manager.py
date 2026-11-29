"""Parquet session storage manager with embedded summary metadata sidecars."""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


class StorageManager:
    """Manages Parquet-based persistence of processed HEV time-series drive logs."""

    def __init__(self, storage_dir: Optional[str | Path] = None):
        if storage_dir is None:
            storage_dir = Path(__file__).resolve().parent.parent.parent / "data" / "processed_parquet"
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _first_valid(series: pd.Series, default: float) -> float:
        valid = series.dropna()
        return float(valid.iloc[0]) if not valid.empty else default

    @staticmethod
    def _last_valid(series: pd.Series, default: float) -> float:
        valid = series.dropna()
        return float(valid.iloc[-1]) if not valid.empty else default

    def compute_session_metadata(self, df: pd.DataFrame, session_id: str) -> Dict[str, Any]:
        """Calculates key summary statistics for high-level indexing."""
        duration_s = 0.0
        if "timestamp_s" in df.columns and len(df) > 1:
            t_valid = df["timestamp_s"].dropna()
            if len(t_valid) > 1:
                duration_s = float(t_valid.iloc[-1] - t_valid.iloc[0])

        def statistic(column, operation, digits=1):
            values = pd.to_numeric(df[column], errors="coerce") if column in df else pd.Series(dtype=float)
            values = values.replace([float("inf"), float("-inf")], float("nan")).dropna()
            if values.empty:
                return None
            value = values.iloc[0] if operation == "first" else values.iloc[-1] if operation == "last" else getattr(values, operation)()
            return round(float(value), digits)

        min_12v = statistic("v_12v_battery", "min", 2)
        max_cell_delta_mv = statistic("hv_cell_delta_mv", "max")
        avg_cell_delta_mv = statistic("hv_cell_delta_mv", "mean")
        start_pack_t = statistic("hv_pack_temp_c", "first")
        end_pack_t = statistic("hv_pack_temp_c", "last")
        ambient_t = statistic("ambient_temp_c", "mean")
        max_mohm = statistic("hv_internal_resistance_mohm", "max")
        avg_mohm = statistic("hv_internal_resistance_mohm", "mean")

        has_12v_brownout = min_12v is not None and min_12v < 11.5
        # This is an unconditioned peak flag, not the diagnostic severity.
        has_cell_imbalance = max_cell_delta_mv is not None and max_cell_delta_mv >= 60.0

        metadata = {
            "session_id": session_id,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "rows": int(len(df)),
            "duration_seconds": round(duration_s, 2),
            "start_pack_temp_c": start_pack_t,
            "end_pack_temp_c": end_pack_t,
            "mean_ambient_temp_c": ambient_t,
            "min_12v_v": min_12v,
            "max_cell_delta_mv": max_cell_delta_mv,
            "avg_cell_delta_mv": avg_cell_delta_mv,
            "max_internal_resistance_mohm": max_mohm,
            "avg_internal_resistance_mohm": avg_mohm,
            "flag_12v_brownout": bool(has_12v_brownout),
            "flag_cell_imbalance": bool(has_cell_imbalance),
        }
        return metadata

    def save_session(
        self,
        df: pd.DataFrame,
        session_id: Optional[str] = None,
        custom_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Saves DataFrame as Parquet with embedded metadata and returns the saved file path."""
        if session_id is None:
            session_id = f"session_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

        meta = self.compute_session_metadata(df, session_id)
        if custom_metadata:
            meta.update(custom_metadata)

        table = pa.Table.from_pandas(df)
        existing_meta = table.schema.metadata or {}
        encoded_meta = {
            **existing_meta,
            b"session_metadata": json.dumps(meta).encode("utf-8"),
        }
        table = table.replace_schema_metadata(encoded_meta)

        out_path = self.storage_dir / f"{session_id}.parquet"
        pq.write_table(table, out_path, compression="snappy")

        sidecar_path = self.storage_dir / f"{session_id}.json"
        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        logger.info("Saved session %s (%d rows) to %s", session_id, len(df), out_path)
        return out_path

    def load_session(self, session_path_or_id: str | Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Loads a Parquet file and extracts its embedded metadata."""
        p = Path(session_path_or_id)
        if not p.exists():
            if not p.suffix:
                p = self.storage_dir / f"{session_path_or_id}.parquet"
            else:
                p = self.storage_dir / session_path_or_id

        if not p.exists():
            raise FileNotFoundError(f"Session file not found: {p}")

        table = pq.read_table(p)
        df = table.to_pandas()

        meta = {}
        if table.schema.metadata and b"session_metadata" in table.schema.metadata:
            meta = json.loads(table.schema.metadata[b"session_metadata"].decode("utf-8"))
        else:
            sidecar = p.with_suffix(".json")
            if sidecar.exists():
                with open(sidecar, "r", encoding="utf-8") as f:
                    meta = json.load(f)

        return df, meta

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Fast index scanning of all available saved sessions."""
        sessions = []
        for sidecar in self.storage_dir.glob("*.json"):
            try:
                with open(sidecar, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    meta["file_path"] = str(sidecar.with_suffix(".parquet"))
                    sessions.append(meta)
            except Exception as e:
                logger.warning("Failed to read metadata for %s: %s", sidecar, e)

        sessions.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return sessions
