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
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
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

# Enable CORS for external React / Vite frontends (e.g. running on localhost:5173 or localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core pipeline singletons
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
def get_telemetry(session_id: str, max_points: int = 500) -> Dict[str, Any]:
    """Returns aligned time-series points formatted for React charts.

    Downsamples long sessions to max_points using uniform sampling for fast UI rendering.
    """
    try:
        df, meta = storage.load_session(session_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    n = len(df)
    if n > max_points:
        step = max(1, n // max_points)
        sampled_df = df.iloc[::step].copy()
    else:
        sampled_df = df.copy()

    # Replace NaNs with None for valid JSON serialization
    clean_records = sampled_df.replace({np.nan: None}).to_dict(orient="records")

    return {
        "session_id": session_id,
        "metadata": meta,
        "total_points": n,
        "returned_points": len(clean_records),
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

    # Evaluate rules and ML
    rule_results = rules.evaluate(df)
    ml_results = ml.predict(df)
    report = DiagnosticReportGenerator.generate(rule_results, ml_results, session_id=session_id)

    return {
        "session_id": session_id,
        "summary": report["summary_line"],
        "confidence_pct": report["confidence_pct"],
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
        drive_df, meta_fault = injector.inject_cell_imbalance_failure(
            base_drive, degraded_cell_resistance_increase_ohm=0.0022
        )
        session_id = f"sim_cell_failure_{int(pd.Timestamp.now().timestamp())}"

    elif req.scenario == "healthy_warm":
        drive_df = generator.generate_drive(
            duration_minutes=req.duration_minutes,
            ambient_temp_c=22.0,
            initial_12v_battery_v=12.6,
        )
        session_id = f"sim_healthy_warm_{int(pd.Timestamp.now().timestamp())}"

    else:  # Custom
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

    # Ingestion & Alignment
    aligned_df = aligner.align(drive_df)
    featured_df = builder.compute_features(aligned_df)

    # Persist
    storage.save_session(featured_df, session_id=session_id)

    # Auto-diagnose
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
    if not file.filename.endswith((".csv", ".txt")):
        raise HTTPException(status_code=400, detail="Uploaded file must be a .csv or .txt FORScan log")

    contents = await file.read()
    temp_dir = PROJECT_ROOT / "data" / "raw_csv"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"upload_{int(pd.Timestamp.now().timestamp())}_{file.filename}"

    with open(temp_path, "wb") as f:
        f.write(contents)

    # Process through pipeline
    try:
        raw_df = parser.parse_file(temp_path)
        aligned_df = aligner.align(raw_df)
        featured_df = builder.compute_features(aligned_df)
        session_id = f"upload_{Path(file.filename).stem}"
        storage.save_session(featured_df, session_id=session_id)
    except Exception as e:
        logger.error("Failed to parse uploaded log: %s", e)
        raise HTTPException(status_code=422, detail=f"Failed to parse FORScan log: {str(e)}")

    # Diagnose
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
            "diagnosis_label": report["diagnosis_label"],
            "v_12v_system": rule_results["v_12v_system"],
            "hv_battery_pack": rule_results["hv_battery_pack"],
            "probability_breakdown": ml_results["probability_breakdown"],
            "shap_attribution": ml_results["shap_attribution"],
        },
    }


# Serve React static assets
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def serve_frontend():
        index_file = STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return JSONResponse({"message": "React frontend index.html not yet built"})
