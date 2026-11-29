"""FORScan CSV log parser and PID schema mapper.

Reads exported FORScan .csv logs (semicolon or comma delimited, 1-line inline
units or 2-line unit headers), normalizes column names against config/pid_schema.json,
converts units to SI (deg C, V, A, km/h, s), and drops malformed rows.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FORScanParser:
    """Parses, cleans, and standardizes FORScan CSV log exports."""

    MISSING_TOKENS = {"", "-", "---", "N/A", "NA", "null", "None", "ERR", "ERROR", "#VALUE!"}

    def __init__(self, schema_path: Optional[str | Path] = None):
        if schema_path is None:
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

        to standard feature names, physical bounds, data types, and target units.
        """
        alias_map = {}
        for mod_name, mod_info in self.schema.get("modules", {}).items():
            for pid_key, pid_info in mod_info.get("pids", {}).items():
                std_name = pid_info["standard_name"]
                unit = pid_info.get("unit", "")
                data_type = pid_info.get("data_type", "float")
                bounds = (pid_info.get("min_valid", -np.inf), pid_info.get("max_valid", np.inf))
                entry = {
                    "standard_name": std_name,
                    "module": mod_name,
                    "target_unit": unit,
                    "data_type": data_type,
                    "min_valid": bounds[0],
                    "max_valid": bounds[1],
                    "description": pid_info.get("description", ""),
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
        semicolon_count = first_line.count(";")
        comma_count = first_line.count(",")
        delimiter = ";" if semicolon_count >= comma_count else ","

        units_by_col: Dict[int, str] = {}
        data_start_line = 1

        if len(lines) > 1:
            second_line = lines[1].strip()
            second_parts = [p.strip() for p in second_line.split(delimiter)]
            unit_tokens = {
                "(s)", "(sec)", "(ms)", "(v)", "(a)", "(c)", "(f)", "(deg c)",
                "(deg f)", "(rpm)", "(km/h)", "(mph)", "(%)", "%", "v", "a", "s", "ms", "rpm",
            }
            is_unit_header = sum(
                1 for p in second_parts
                if p.lower() in unit_tokens or (p.startswith("(") and p.endswith(")"))
            ) >= max(2, len(second_parts) // 3)

            if is_unit_header:
                data_start_line = 2
                for idx, u in enumerate(second_parts):
                    clean_u = u.strip("() ").lower()
                    units_by_col[idx] = clean_u

        return delimiter, data_start_line, units_by_col

    @staticmethod
    def _extract_header_and_unit(raw_col: str) -> Tuple[str, str]:
        """Extracts cleaned PID name and inline unit from headers like 'BATT_CHAR [SOC](%)' or 'V_CELL_MAX [V]'."""
        cleaned = raw_col.strip().strip('"')
        unit = ""

        # Check trailing (...) first so 'BATT_CHAR [SOC](%)' preserves 'BATT_CHAR [SOC]' and extracts '%'
        if cleaned.endswith(")") and "(" in cleaned:
            lpar = cleaned.rfind("(")
            unit = cleaned[lpar + 1:-1].strip().lower()
            cleaned = cleaned[:lpar].strip()
        elif cleaned.endswith("]") and "[" in cleaned:
            lbrk = cleaned.rfind("[")
            unit = cleaned[lbrk + 1:-1].strip().lower()
            cleaned = cleaned[:lbrk].strip()

        return cleaned, unit

    def parse_file(self, file_path: str | Path) -> pd.DataFrame:
        """Parses a FORScan CSV file, maps columns to standard names,
        converts units (including time(ms) -> timestamp_s), preserves string state columns,
        and drops corrupted frames.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        delimiter, data_start_line, units_by_col = self.detect_format(path)

        with open(path, "r", encoding="utf-8", errors="replace") as f:
            raw_header = f.readline().strip().split(delimiter)

        col_mapping: Dict[int, Dict[str, Any]] = {}
        time_col_idx: Optional[int] = None

        for idx, col_name in enumerate(raw_header):
            cleaned, inline_unit = self._extract_header_and_unit(col_name)
            if idx in units_by_col and not inline_unit:
                inline_unit = units_by_col[idx]

            if cleaned.lower() in {"time", "timestamp", "t", "seconds", "sec", "ms", "time (sec)", "time(s)", "time(ms)"}:
                time_col_idx = idx
                col_mapping[idx] = {
                    "standard_name": "timestamp_s",
                    "module": "TIME",
                    "data_type": "float",
                    "source_unit": inline_unit or ("ms" if "ms" in cleaned.lower() else "s"),
                    "min_valid": 0.0,
                    "max_valid": 1e12,
                }
                continue

            # Try exact match first, then stripped alphanumeric and pre-bracket base name (e.g. 'BATT_CHAR [SOC]')
            upper_name = cleaned.upper()
            alpha_name = "".join(c for c in cleaned if c.isalnum()).upper()
            base_cleaned = cleaned[:cleaned.find("[")].strip() if "[" in cleaned else cleaned
            base_upper = base_cleaned.upper()
            base_alpha = "".join(c for c in base_cleaned if c.isalnum()).upper()

            entry = (
                self.alias_map.get(upper_name)
                or self.alias_map.get(alpha_name)
                or self.alias_map.get(base_upper)
                or self.alias_map.get(base_alpha)
            )

            if entry:
                col_info = dict(entry)
                col_info["source_unit"] = inline_unit or col_info.get("target_unit", "")
                col_mapping[idx] = col_info
            else:
                logger.debug("Unmapped column: %s", cleaned)

        if time_col_idx is None:
            time_col_idx = 0
            col_mapping[0] = {
                "standard_name": "timestamp_s",
                "module": "TIME",
                "data_type": "float",
                "source_unit": "s",
                "min_valid": 0.0,
                "max_valid": 1e12,
            }

        df_raw = pd.read_csv(
            path,
            delimiter=delimiter,
            skiprows=data_start_line,
            header=None,
            dtype=str,
            keep_default_na=False,
            on_bad_lines="skip",
            engine="python",
        )

        clean_cols: Dict[str, pd.Series] = {}
        for idx, info in col_mapping.items():
            std_name = info["standard_name"]
            if idx >= df_raw.shape[1]:
                clean_cols[std_name] = pd.Series(np.nan, index=df_raw.index)
                continue

            raw_series = df_raw.iloc[:, idx].astype(str).str.strip()
            is_missing = raw_series.isin(self.MISSING_TOKENS)

            if info.get("data_type", "float") == "string":
                s_str = raw_series.where(~is_missing, other=np.nan)
                clean_cols[std_name] = s_str
                continue

            # Support European comma decimals in exported CSVs
            numeric_str = raw_series.where(~is_missing, other=np.nan).str.replace(",", ".", regex=False)
            s_num = pd.to_numeric(numeric_str, errors="coerce")

            unit = str(info.get("source_unit", "")).lower()
            if std_name == "timestamp_s" and unit in {"ms", "msec", "millisecond", "milliseconds"}:
                s_num = s_num / 1000.0
            elif ("f" in unit and "deg" in unit) or unit in {"f", "deg f", "fahrenheit", "°f"}:
                s_num = (s_num - 32.0) * 5.0 / 9.0
            elif unit in {"mph", "mi/h"}:
                s_num = s_num * 1.60934
            elif unit in {"mv", "millivolt"} and std_name != "timestamp_s":
                s_num = s_num / 1000.0

            min_v = info.get("min_valid", -np.inf)
            max_v = info.get("max_valid", np.inf)
            s_num = s_num.where((s_num >= min_v) & (s_num <= max_v), other=np.nan)
            clean_cols[std_name] = s_num

        df_clean = pd.DataFrame(clean_cols)

        if "timestamp_s" in df_clean.columns:
            # Keep float64 so merge_asof succeeds even if all parsed timestamps are whole seconds
            df_clean["timestamp_s"] = df_clean["timestamp_s"].astype("float64")
            df_clean = df_clean.dropna(subset=["timestamp_s"]).sort_values("timestamp_s").reset_index(drop=True)
            if len(df_clean) > 0 and df_clean["timestamp_s"].iloc[0] > 1000.0:
                df_clean["timestamp_s"] = df_clean["timestamp_s"] - df_clean["timestamp_s"].iloc[0]

        return df_clean


CsvIngestor = FORScanParser
