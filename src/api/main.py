"""FastAPI Backend Server for Hybrid Battery Fault Isolator.

Exposes REST API endpoints for:
- Vehicle specifications & calibration thresholds
- Saved drive session indexing & loading
- Synthetic drive generation & fault injection
- Raw FORScan CSV log upload & real-time ingestion
- Full diagnostic engine execution (Deterministic Rules + ML Isolator + SHAP)
- Time-series telemetry streaming for React charts
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
from uuid import uuid4
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pandas as pd

from src.diagnostics.ml_isolator import MLFaultIsolator
from src.diagnostics.report_generator import DiagnosticReportGenerator
from src.diagnostics.rule_evaluator import RuleEvaluator
from src.ingestion.feature_builder import PhysicsFeatureBuilder
from src.ingestion.forscan_parser import FORScanParser
from src.ingestion.storage_manager import StorageManager
from src.ingestion.time_aligner import TimeGridAligner
from src.simulation.drive_generator import DriveGenerator
from src.simulation.fault_injector import FaultInjector

logger = logging.getLogger("api_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = FastAPI(
    title="Hybrid Battery Fault Isolator API",
    description="Diagnostic engine separating cold-weather 12V brownouts from HV pack degradation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

parser = FORScanParser()
aligner = TimeGridAligner()
builder = PhysicsFeatureBuilder()
storage = StorageManager()
rules = RuleEvaluator()
ml = MLFaultIsolator()
generator = DriveGenerator()
injector = FaultInjector()


class SimulationRequest(BaseModel):
    scenario: str = "cold_morning"  # "cold_morning", "cell_failure", "healthy_warm", "custom"
    duration_minutes: float = 20.0
    ambient_temp_c: float = -6.0
    initial_12v_battery_v: float = 12.1
    fault_override: Optional[str] = None  # "12v_dip", "cold_sag", "cell_failure"


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Returns system status and model readiness."""
    return {
        "status": "healthy",
        "service": "Hybrid Battery Fault Isolator",
        "ml_model_loaded": ml.classifier is not None,
        "explainer_loaded": ml.explainer is not None,
    }


@app.get("/api/vehicle")
def get_vehicle_specs() -> Dict[str, Any]:
    """Returns declarative vehicle specifications and diagnostic thresholds."""
    config_path = PROJECT_ROOT / "config" / "vehicle_profile.json"
    if not config_path.exists():
        raise HTTPException(status_code=404, detail="Vehicle profile config not found")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/sessions")
def list_sessions() -> List[Dict[str, Any]]:
    """Returns metadata for all persisted drive sessions."""
    return storage.list_sessions()


@app.get("/api/telemetry/{session_id}")
def get_telemetry(session_id: str, max_points: int = Query(500, ge=2, le=100000)) -> Dict[str, Any]:
    """Returns aligned time-series points formatted for React charts.

    Downsamples long sessions using extremum-preserving smart sampling so critical
    transients (12V wake-up sag, peak cell spread spikes, peak resistance) are always
    preserved at exact fidelity without smoothing or skipping.
    """
    try:
        df, meta = storage.load_session(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    # Recompute derived values without overwriting the original saved session.
    df = builder.compute_features(df).reset_index(drop=True)
    fresh_meta = storage.compute_session_metadata(df, session_id)
    meta = {**meta, **{k: v for k, v in fresh_meta.items() if k != "created_at"}}
    n = len(df)
    if n > max_points:
        critical_indices = {0, n - 1}

        # Preserve full startup window (first 20 s) so key-on 12V wake-up transients aren't smoothed away
        if "timestamp_s" in df.columns:
            startup_idx = df.index[(df["timestamp_s"] - df["timestamp_s"].min()) <= 20.0].tolist()
            critical_indices.update(startup_idx)

        # Preserve exact min/max rows so plotted peaks match KPI card values
        for col in ["v_12v_battery", "hv_cell_delta_mv", "hv_pack_current_a", "hv_internal_resistance_mohm", "hv_pack_temp_c"]:
            if col in df.columns and df[col].notna().any():
                critical_indices.add(df[col].idxmin())
                critical_indices.add(df[col].idxmax())
                # Keep gap boundaries so charts don't interpolate across telemetry dropouts
                missing = df[col].isna().to_numpy()
                edges = np.flatnonzero(missing[1:] != missing[:-1])
                critical_indices.update(edges.tolist())
                critical_indices.update((edges + 1).tolist())

        remaining_indices = [i for i in df.index if i not in critical_indices]
        needed_points = max(0, max_points - len(critical_indices))
        if len(remaining_indices) > needed_points:
            positions = np.linspace(0, len(remaining_indices) - 1, needed_points, dtype=int)
            sampled_remaining = [remaining_indices[i] for i in positions]
        else:
            sampled_remaining = remaining_indices

        all_selected = sorted(list(critical_indices) + list(sampled_remaining))
        sampled_df = df.loc[all_selected].copy()
    else:
        sampled_df = df.copy()

    clean_records = sampled_df.replace({np.nan: None, np.inf: None, -np.inf: None}).to_dict(orient="records")

    return {
        "session_id": session_id,
        "metadata": meta,
        "total_points": n,
        "returned_points": len(clean_records),
        "sampling_note": "Point budget is soft: startup, extrema, endpoints and missing-data boundaries are preserved. Diagnosis uses all rows.",
        "data": clean_records,
    }


@app.post("/api/diagnose/{session_id}")
def run_diagnosis(session_id: str) -> Dict[str, Any]:
    """Runs deterministic safety rules, ML root-cause classification,

    and SHAP attribution on the specified drive session.
    """
    try:
        df, meta = storage.load_session(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    df = builder.compute_features(df)
    rule_results = rules.evaluate(df)
    ml_results = ml.predict(df)
    report = DiagnosticReportGenerator.generate(rule_results, ml_results, session_id=session_id)

    return {
        "session_id": session_id,
        "summary": report["summary_line"],
        "confidence_pct": report["confidence_pct"],
        "ml_confidence_pct": report["ml_confidence_pct"],
        "ml_diagnosis_label": report["ml_diagnosis_label"],
        "diagnosis_label": report["diagnosis_label"],
        "v_12v_system": rule_results["v_12v_system"],
        "hv_battery_pack": rule_results["hv_battery_pack"],
        "probability_breakdown": ml_results["probability_breakdown"],
        "shap_attribution": ml_results["shap_attribution"],
        "findings": rule_results.get("findings", []),
        "markdown_report": report["markdown"],
    }


@app.post("/api/simulate")
def simulate_drive(req: SimulationRequest) -> Dict[str, Any]:
    """Generates a synthetic drive session, runs ingestion, and persists Parquet."""
    if req.scenario == "cold_morning":
        base_drive = generator.generate_drive(
            duration_minutes=req.duration_minutes,
            ambient_temp_c=-6.0,
            initial_12v_battery_v=12.1,
        )
        drive_df, meta_fault = injector.inject_combined_cold_and_12v(
            base_drive, ambient_c=-6.0, dip_voltage_v=11.1
        )
        session_id = f"sim_cold_morning_{int(pd.Timestamp.now().timestamp())}"

    elif req.scenario == "cell_failure":
        base_drive = generator.generate_drive(
            duration_minutes=req.duration_minutes,
            ambient_temp_c=18.0,
            initial_12v_battery_v=12.5,
        )
        # Mix severity: ~half the runs are a red severe pack, half a yellow
        # warning-level (probable minor imbalance) pack.
        rng = np.random.default_rng()
        if rng.random() < 0.5:
            r_extra, fade, tag = rng.uniform(0.0018, 0.0028), rng.uniform(80.0, 110.0), "severe"
        else:
            r_extra, fade, tag = rng.uniform(0.0008, 0.0015), rng.uniform(28.0, 40.0), "warning"
        drive_df, meta_fault = injector.inject_cell_imbalance_failure(
            base_drive, degraded_cell_resistance_increase_ohm=float(r_extra), capacity_fade_pct=float(fade)
        )
        session_id = f"sim_cell_{tag}_{int(pd.Timestamp.now().timestamp())}"

    elif req.scenario == "healthy_warm":
        drive_df = generator.generate_drive(
            duration_minutes=req.duration_minutes,
            ambient_temp_c=22.0,
            initial_12v_battery_v=12.6,
        )
        session_id = f"sim_healthy_warm_{int(pd.Timestamp.now().timestamp())}"

    else:
        drive_df = generator.generate_drive(
            duration_minutes=req.duration_minutes,
            ambient_temp_c=req.ambient_temp_c,
            initial_12v_battery_v=req.initial_12v_battery_v,
        )
        if req.fault_override == "12v_dip":
            drive_df, _ = injector.inject_12v_wakeup_brownout(drive_df, dip_voltage_v=11.1)
        elif req.fault_override == "cell_failure":
            drive_df, _ = injector.inject_cell_imbalance_failure(drive_df, degraded_cell_resistance_increase_ohm=0.0022)
        elif req.fault_override == "cold_sag":
            drive_df, _ = injector.inject_cold_soak_sag(drive_df, start_ambient_c=req.ambient_temp_c)
        session_id = f"sim_custom_{int(pd.Timestamp.now().timestamp())}"

    aligned_df = aligner.align(drive_df)
    featured_df = builder.compute_features(aligned_df)

    storage.save_session(featured_df, session_id=session_id)

    rule_results = rules.evaluate(featured_df)
    ml_results = ml.predict(featured_df)
    report = DiagnosticReportGenerator.generate(rule_results, ml_results, session_id=session_id)

    return {
        "status": "success",
        "session_id": session_id,
        "rows": len(featured_df),
        "diagnosis": {
            "summary": report["summary_line"],
            "confidence_pct": report["confidence_pct"],
            "ml_confidence_pct": report["ml_confidence_pct"],
            "ml_diagnosis_label": report["ml_diagnosis_label"],
            "diagnosis_label": report["diagnosis_label"],
            "v_12v_system": rule_results["v_12v_system"],
            "hv_battery_pack": rule_results["hv_battery_pack"],
            "probability_breakdown": ml_results["probability_breakdown"],
            "shap_attribution": ml_results["shap_attribution"],
        },
    }


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Uploads a raw FORScan CSV file, processes through pipeline, and saves as session."""
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename.lower().endswith((".csv", ".txt")):
        raise HTTPException(status_code=400, detail="Uploaded file must be a .csv or .txt FORScan log")

    contents = await file.read()
    temp_dir = PROJECT_ROOT / "data" / "raw_csv"
    temp_dir.mkdir(parents=True, exist_ok=True)
    upload_id = uuid4().hex
    safe_name = re.sub(r"[^\w. -]", "_", filename)
    temp_path = temp_dir / f"upload_{upload_id}_{safe_name}"

    with open(temp_path, "wb") as f:
        f.write(contents)

    try:
        raw_df = parser.parse_file(temp_path)
        aligned_df = aligner.align(raw_df)
        featured_df = builder.compute_features(aligned_df)
        session_id = f"upload_{Path(safe_name).stem}_{upload_id}"
        storage.save_session(featured_df, session_id=session_id, custom_metadata={"source_filename": filename})
    except Exception as e:
        logger.error("Failed to parse uploaded log: %s", e)
        raise HTTPException(status_code=422, detail=f"Failed to parse FORScan log: {str(e)}")

    rule_results = rules.evaluate(featured_df)
    ml_results = ml.predict(featured_df)
    report = DiagnosticReportGenerator.generate(rule_results, ml_results, session_id=session_id)

    return {
        "status": "success",
        "session_id": session_id,
        "rows": len(featured_df),
        "diagnosis": {
            "summary": report["summary_line"],
            "confidence_pct": report["confidence_pct"],
            "ml_confidence_pct": report["ml_confidence_pct"],
            "ml_diagnosis_label": report["ml_diagnosis_label"],
            "diagnosis_label": report["diagnosis_label"],
            "v_12v_system": rule_results["v_12v_system"],
            "hv_battery_pack": rule_results["hv_battery_pack"],
            "probability_breakdown": ml_results["probability_breakdown"],
            "shap_attribution": ml_results["shap_attribution"],
        },
    }


@app.get("/")
def api_root() -> Dict[str, str]:
    """API root index pointing to interactive docs and health status."""
    return {
        "service": "Hybrid Battery Fault Isolator API",
        "status": "healthy",
        "docs": "/docs",
        "health": "/api/health",
    }
