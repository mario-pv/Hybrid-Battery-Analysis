"""End-to-End Pipeline & Diagnostic Demo Runner.

Executes Stages 1 through 6:
1. Generates realistic raw FORScan CSV files with semicolon delimiters and 2-line headers.
2. Ingests and standardizes columns using config/pid_schema.json.
3. Aligns multi-module timestamps onto a uniform 250 ms (4 Hz) clock grid with bounded ffill.
4. Computes electrochemical and thermal physics features (cell delta, R_int, soak state).
5. Persists drive sessions to compressed Parquet with embedded indexing metadata.
6. Evaluates deterministic ECU rules and runs ML temperature-conditioned root-cause isolation.
7. Prints executive diagnostic reports.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys

# Ensure root in path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diagnostics.ml_isolator import MLFaultIsolator
from src.diagnostics.report_generator import DiagnosticReportGenerator
from src.diagnostics.rule_evaluator import RuleEvaluator
from src.ingestion.feature_builder import PhysicsFeatureBuilder
from src.ingestion.forscan_parser import FORScanParser
from src.ingestion.storage_manager import StorageManager
from src.ingestion.time_aligner import TimeGridAligner
from src.simulation.drive_generator import DriveGenerator
from src.simulation.fault_injector import FaultInjector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("demo_runner")


def run_pipeline_on_file(
    file_path: Path,
    session_id: str,
    parser: FORScanParser,
    aligner: TimeGridAligner,
    builder: PhysicsFeatureBuilder,
    storage: StorageManager,
    rules: RuleEvaluator,
    ml: MLFaultIsolator,
) -> None:
    """Executes stages 1-6 on a single raw FORScan CSV file."""
    logger.info("================================================================================")
    logger.info("Processing Session: %s", session_id)
    logger.info("Raw Input File: %s", file_path)
    logger.info("================================================================================")

    # Stage 1 & 2: Parse raw CSV & map units/schema
    raw_df = parser.parse_file(file_path)
    logger.info("Stage 1 & 2 Complete: Ingested %d raw rows across 4 CAN modules", len(raw_df))

    # Stage 3: Time-Grid Alignment (250 ms)
    aligned_df = aligner.align(raw_df)
    logger.info("Stage 3 Complete: Aligned onto uniform 250ms grid (%d rows)", len(aligned_df))

    # Stage 4: Physics Feature Calculation
    featured_df = builder.compute_features(aligned_df)
    logger.info("Stage 4 Complete: Computed cell spread, internal resistance, and drive states")

    # Stage 5: Parquet Storage
    parquet_path = storage.save_session(featured_df, session_id=session_id)
    logger.info("Stage 5 Complete: Persisted session Parquet to %s", parquet_path)

    # Stage 6: Deterministic Rules & ML Inference
    rule_results = rules.evaluate(featured_df)
    ml_results = ml.predict(featured_df)

    # Format Executive Diagnosis Report
    report = DiagnosticReportGenerator.generate(rule_results, ml_results, session_id=session_id)

    print("\n" + "=" * 70)
    print(report["plain_text"])
    print("=" * 70)
    print("Probability Breakdown:")
    for hyp, prob in ml_results["probability_breakdown"].items():
        print(f"  - {hyp}: {prob:.1f}%")
    print("\nTop Contributing Physics Signals (SHAP Attribution):")
    for item in ml_results["shap_attribution"][:4]:
        print(f"  - {item['feature']}: {item['value']} (SHAP Impact: {item['impact']:+.3f}, {item['direction']})")
    print("=" * 70 + "\n")


def main():
    """Generates synthetic drives, runs full pipeline, and tests fault isolation."""
    data_dir = PROJECT_ROOT / "data"
    raw_dir = data_dir / "raw_csv"
    raw_dir.mkdir(parents=True, exist_ok=True)

    generator = DriveGenerator()
    injector = FaultInjector()

    parser = FORScanParser()
    aligner = TimeGridAligner()
    builder = PhysicsFeatureBuilder()
    storage = StorageManager()
    rules = RuleEvaluator()
    ml = MLFaultIsolator()

    # -------------------------------------------------------------------------
    # Scenario A: The Real-World 20°F (-6°C) Morning 12V BMS Wake-Up Sag
    # (Matches user's exact specification)
    # -------------------------------------------------------------------------
    logger.info("Generating Scenario A: 20°F Morning 12V Wake-up Drop & Cold HV Impedance...")
    base_cold = generator.generate_drive(
        duration_minutes=30.0,
        ambient_temp_c=-6.0,
        initial_12v_battery_v=12.1,
    )
    drive_cold, _ = injector.inject_combined_cold_and_12v(
        base_cold,
        ambient_c=-6.0,
        dip_voltage_v=11.1,
    )
    csv_a = generator.export_forscan_csv(
        drive_cold,
        raw_dir / "drive_20261115_cold_morning_12v_sag.csv",
        delimiter=";",
        two_line_header=True,
    )

    run_pipeline_on_file(csv_a, "cold_morning_12v_wake_up", parser, aligner, builder, storage, rules, ml)

    # -------------------------------------------------------------------------
    # Scenario B: True Hardware High-Voltage Cell Degradation Failure
    # -------------------------------------------------------------------------
    logger.info("Generating Scenario B: High-Voltage Defective Cell Group Failure...")
    base_hw = generator.generate_drive(
        duration_minutes=25.0,
        ambient_temp_c=18.0,
        initial_12v_battery_v=12.5,
    )
    drive_hw, _ = injector.inject_cell_imbalance_failure(
        base_hw,
        degraded_cell_resistance_increase_ohm=0.0022,
    )
    csv_b = generator.export_forscan_csv(
        drive_hw,
        raw_dir / "drive_20261115_hv_cell_failure.csv",
        delimiter=";",
        two_line_header=True,
    )

    run_pipeline_on_file(csv_b, "hv_cell_group_degradation", parser, aligner, builder, storage, rules, ml)

    # -------------------------------------------------------------------------
    # Scenario C: Completely Healthy Warm Drive
    # -------------------------------------------------------------------------
    logger.info("Generating Scenario C: Baseline Healthy Warm Drive...")
    drive_healthy = generator.generate_drive(
        duration_minutes=20.0,
        ambient_temp_c=22.0,
        initial_12v_battery_v=12.6,
    )
    csv_c = generator.export_forscan_csv(
        drive_healthy,
        raw_dir / "drive_20261115_healthy_warm.csv",
        delimiter=";",
        two_line_header=True,
    )

    run_pipeline_on_file(csv_c, "healthy_warm_baseline", parser, aligner, builder, storage, rules, ml)

    logger.info("All end-to-end pipeline scenarios completed successfully!")


if __name__ == "__main__":
    main()
