"""Partitioned Parquet Storage Manager (Stage 5).

Persists processed vehicle drive sessions as compressed .parquet files
with embedded metadata (start temp, duration, min 12V dip, max HV cell delta).
Optimized for ultra-fast query and multi-session retrieval (<1s across 30 days of drives).
"""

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

    def compute_session_metadata(self, df: pd.DataFrame, session_id: str) -> Dict[str, Any]:
        """Calculates key summary statistics for high-level indexing."""
        duration_s = 0.0
        if "timestamp_s" in df.columns and len(df) > 1:
            duration_s = float(df["timestamp_s"].iloc[-1] - df["timestamp_s"].iloc[0])

        min_12v = float(df["v_12v_battery"].min()) if "v_12v_battery" in df.columns else 12.6
        max_cell_delta_mv = float(df["hv_cell_delta_mv"].max()) if "hv_cell_delta_mv" in df.columns else 0.0
        avg_cell_delta_mv = float(df["hv_cell_delta_mv"].mean()) if "hv_cell_delta_mv" in df.columns else 0.0
        
        start_pack_t = float(df["hv_pack_temp_c"].iloc[0]) if "hv_pack_temp_c" in df.columns and len(df) > 0 else 20.0
        end_pack_t = float(df["hv_pack_temp_c"].iloc[-1]) if "hv_pack_temp_c" in df.columns and len(df) > 0 else 20.0
        ambient_t = float(df["ambient_temp_c"].mean()) if "ambient_temp_c" in df.columns else 20.0

        max_mohm = float(df["hv_internal_resistance_mohm"].max()) if "hv_internal_resistance_mohm" in df.columns else 120.0
        avg_mohm = float(df["hv_internal_resistance_mohm"].mean()) if "hv_internal_resistance_mohm" in df.columns else 120.0

        # Suspect flag check
        has_12v_brownout = min_12v < 11.5
        has_cell_imbalance = max_cell_delta_mv >= 60.0

        metadata = {
            "session_id": session_id,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "rows": int(len(df)),
            "duration_seconds": round(duration_s, 2),
            "start_pack_temp_c": round(start_pack_t, 1),
            "end_pack_temp_c": round(end_pack_t, 1),
            "mean_ambient_temp_c": round(ambient_t, 1),
            "min_12v_v": round(min_12v, 2),
            "max_cell_delta_mv": round(max_cell_delta_mv, 1),
            "avg_cell_delta_mv": round(avg_cell_delta_mv, 1),
            "max_internal_resistance_mohm": round(max_mohm, 1),
            "avg_internal_resistance_mohm": round(avg_mohm, 1),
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

        # Build PyArrow table and embed custom metadata
        table = pa.Table.from_pandas(df)
        existing_meta = table.schema.metadata or {}
        # PyArrow expects bytes for key/value in metadata
        encoded_meta = {
            **existing_meta,
            b"session_metadata": json.dumps(meta).encode("utf-8")
        }
        table = table.replace_schema_metadata(encoded_meta)

        out_path = self.storage_dir / f"{session_id}.parquet"
        pq.write_table(table, out_path, compression="snappy")

        # Also write companion JSON sidecar for instant index reading without opening parquet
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
            # Check sidecar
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

        # Sort by creation time descending
        sessions.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return sessions

