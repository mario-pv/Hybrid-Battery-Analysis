"""FORScan CSV Parser and Schema Mapper (Stage 1 & 2).

Reads raw exported FORScan .csv drive logs (which frequently use semicolon delimiters
and two-line unit headers) or standard logs, maps verbose PID headers to standardized
snake_case feature names using config/pid_schema.json, normalizes units to SI (deg C,
V, A, km/h), and filters out malformed or dropped frames.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FORScanParser:
    """Parses, cleans, and standardizes FORScan CSV log exports."""

    def __init__(self, schema_path: Optional[str | Path] = None):
        if schema_path is None:
            # Default to ../../config/pid_schema.json relative to this file
            schema_path = Path(__file__).resolve().parent.parent.parent / "config" / "pid_schema.json"
        self.schema_path = Path(schema_path)
        self.schema = self._load_schema()
        self.alias_map = self._build_alias_map()

    def _load_schema(self) -> Dict[str, Any]:
        """Loads PID mapping schema from JSON."""
        if not self.schema_path.exists():
            raise FileNotFoundError(f"PID schema not found at {self.schema_path}")
        with open(self.schema_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_alias_map(self) -> Dict[str, Dict[str, Any]]:
        """Builds lookup table mapping all known PID aliases and column patterns

        to standard feature names, physical bounds, and target units.
        """
        alias_map = {}
        for mod_name, mod_info in self.schema.get("modules", {}).items():
            for pid_key, pid_info in mod_info.get("pids", {}).items():
                std_name = pid_info["standard_name"]
                unit = pid_info.get("unit", "")
                bounds = (pid_info.get("min_valid", -np.inf), pid_info.get("max_valid", np.inf))
                entry = {
                    "standard_name": std_name,
                    "module": mod_name,
                    "target_unit": unit,
                    "min_valid": bounds[0],
                    "max_valid": bounds[1],
                    "description": pid_info.get("description", "")
                }
                # Map exact key, formatted like BECM.V_CELL_MAX, standard name, and aliases
                alias_map[pid_key.upper()] = entry
                alias_map[f"{mod_name}.{pid_key}".upper()] = entry
                alias_map[std_name.upper()] = entry
                for alias in pid_info.get("aliases", []):
                    alias_map[alias.upper()] = entry
                    # Also strip punctuation/spaces for fuzzy fallback
                    clean_alias = "".join(c for c in alias if c.isalnum()).upper()
                    alias_map[clean_alias] = entry
        return alias_map

    def detect_format(self, file_path: Path) -> Tuple[str, int, Dict[int, str]]:
        """Detects delimiter (semicolon vs comma) and header depth (1-line vs 2-line).

        Returns:
            delimiter: ';' or ','
            data_start_line: 1 (single header) or 2 (names + units header)
            units_by_col: mapping from column index to detected raw unit string
        """
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [f.readline() for _ in range(5)]

        if not lines or not lines[0].strip():
            raise ValueError(f"Empty or unreadable file: {file_path}")

        first_line = lines[0]
        # Count semicolons vs commas
        semicolon_count = first_line.count(";")
        comma_count = first_line.count(",")
        delimiter = ";" if semicolon_count >= comma_count else ","

        # Check line 2 for units (FORScan typically has '(sec)', '(V)', '(deg C)', etc.)
        units_by_col: Dict[int, str] = {}
        data_start_line = 1

        if len(lines) > 1:
            second_line = lines[1].strip()
            second_parts = [p.strip() for p in second_line.split(delimiter)]
            # If several items in second line are wrapped in parentheses or match known unit tokens
            unit_tokens = {"(s)", "(sec)", "(v)", "(a)", "(c)", "(f)", "(deg c)", "(deg f)", "(rpm)", "(km/h)", "(mph)", "(%)", "%", "v", "a", "s", "rpm"}
            is_unit_header = sum(1 for p in second_parts if p.lower() in unit_tokens or (p.startswith("(") and p.endswith(")"))) >= max(2, len(second_parts) // 3)

            if is_unit_header:
                data_start_line = 2
                for idx, u in enumerate(second_parts):
                    clean_u = u.strip("() ").lower()
                    units_by_col[idx] = clean_u

        return delimiter, data_start_line, units_by_col

    def parse_file(self, file_path: str | Path) -> pd.DataFrame:
        """Parses a FORScan CSV file, maps columns to standard names,

        converts units, and drops corrupted frames.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        delimiter, data_start_line, units_by_col = self.detect_format(path)

        # Read the raw header line
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            raw_header = f.readline().strip().split(delimiter)

        # Match columns to standard names
        col_mapping: Dict[int, Dict[str, Any]] = {}
        time_col_idx: Optional[int] = None

        for idx, col_name in enumerate(raw_header):
            cleaned = col_name.strip().strip('"')
            # Extract bracketed unit if present e.g. "V_CELL_MAX [V]"
            bracketed_unit = ""
            if "[" in cleaned and "]" in cleaned:
                bracketed_unit = cleaned[cleaned.find("[")+1:cleaned.find("]")].strip().lower()
                cleaned = cleaned[:cleaned.find("[")].strip()
            elif "(" in cleaned and ")" in cleaned:
                bracketed_unit = cleaned[cleaned.find("(")+1:cleaned.find(")")].strip().lower()
                cleaned = cleaned[:cleaned.find("(")].strip()

            if idx in units_by_col and not bracketed_unit:
                bracketed_unit = units_by_col[idx]

            # Check if this is the time column
            if cleaned.lower() in {"time", "timestamp", "t", "seconds", "sec", "time (sec)", "time(s)"}:
                time_col_idx = idx
                col_mapping[idx] = {
                    "standard_name": "timestamp_s",
                    "module": "TIME",
                    "source_unit": bracketed_unit or "s",
                    "min_valid": 0.0,
                    "max_valid": 1e9,
                }
                continue

            # Lookup in alias map
            upper_name = cleaned.upper()
            alpha_name = "".join(c for c in cleaned if c.isalnum()).upper()
            entry = self.alias_map.get(upper_name) or self.alias_map.get(alpha_name)

            if entry:
                col_info = dict(entry)
                col_info["source_unit"] = bracketed_unit or col_info.get("target_unit", "")
                col_mapping[idx] = col_info
            else:
                logger.debug("Unmapped column: %s", cleaned)

        if time_col_idx is None:
            # If no time header, look if column 0 looks like incremental time
            time_col_idx = 0
            col_mapping[0] = {
                "standard_name": "timestamp_s",
                "module": "TIME",
                "source_unit": "s",
                "min_valid": 0.0,
                "max_valid": 1e9,
            }

        # Read data rows with pandas
        skiprows = data_start_line
        df_raw = pd.read_csv(
            path,
            delimiter=delimiter,
            skiprows=skiprows,
            header=None,
            dtype=str,
            on_bad_lines="skip",
            engine="python",
        )

        # Standardize columns
        records: Dict[str, List[float]] = {info["standard_name"]: [] for info in col_mapping.values()}

        for _, row in df_raw.iterrows():
            # Validate row length
            for idx, info in col_mapping.items():
                std_name = info["standard_name"]
                if idx >= len(row):
                    records[std_name].append(np.nan)
                    continue

                raw_val = str(row[idx]).strip()
                # Clean malformed entries
                if raw_val in {"", "---", "N/A", "null", "None", "ERR", "ERROR", "#VALUE!"}:
                    records[std_name].append(np.nan)
                    continue

                try:
                    val = float(raw_val.replace(",", "."))  # Handle European comma decimals
                except ValueError:
                    records[std_name].append(np.nan)
                    continue

                # Unit conversion if required
                unit = info.get("source_unit", "").lower()
                if "f" in unit and "deg" in unit or unit in {"f", "deg f", "fahrenheit"}:
                    val = (val - 32.0) * 5.0 / 9.0  # Fahrenheit to Celsius
                elif unit in {"mph", "mi/h"}:
                    val = val * 1.60934  # mph to km/h
                elif unit in {"mv", "millivolt"}:
                    val = val / 1000.0  # mV to V

                # Physical bounds check
                min_v = info.get("min_valid", -np.inf)
                max_v = info.get("max_valid", np.inf)
                if val < min_v or val > max_v:
                    # Sensor glitch / out-of-bounds artifact -> mark NaN for bounded ffill
                    records[std_name].append(np.nan)
                else:
                    records[std_name].append(val)

        df_clean = pd.DataFrame(records)

        # Ensure timestamp is monotonically non-decreasing
        if "timestamp_s" in df_clean.columns:
            df_clean = df_clean.dropna(subset=["timestamp_s"]).sort_values("timestamp_s").reset_index(drop=True)
            # Offset timestamp to zero if it started with an epoch or arbitrary offset
            if len(df_clean) > 0 and df_clean["timestamp_s"].iloc[0] > 1000.0:
                df_clean["timestamp_s"] = df_clean["timestamp_s"] - df_clean["timestamp_s"].iloc[0]

        return df_clean


# Alias for compatibility with Stage 1 naming
CsvIngestor = FORScanParser

