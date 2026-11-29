"""End-to-end pipeline demo runner for the Hybrid Battery Fault Isolator."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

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
    """Runs ingestion, alignment, feature extraction, and diagnostics on a FORScan CSV."""
    logger.info("================================================================================")
    logger.info("Processing Session: %s", session_id)
    logger.info("Raw Input File: %s", file_path)
    logger.info("================================================================================")

    raw_df = parser.parse_file(file_path)
    logger.info("Stage 1 & 2 Complete: Ingested %d raw rows across 4 CAN modules", len(raw_df))

    aligned_df = aligner.align(raw_df)
    logger.info("Stage 3 Complete: Aligned onto uniform 250ms grid (%d rows)", len(aligned_df))

    featured_df = builder.compute_features(aligned_df)
    logger.info("Stage 4 Complete: Computed cell spread, internal resistance, and drive states")

    parquet_path = storage.save_session(featured_df, session_id=session_id)
    logger.info("Stage 5 Complete: Persisted session Parquet to %s", parquet_path)

    rule_results = rules.evaluate(featured_df)
    ml_results = ml.predict(featured_df)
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

    # Scenario A: 20 F (-6 C) cold morning with 12V BMS wake-up sag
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

    # Scenario B: High-voltage cell degradation
    logger.info("Generating Scenario B: High-Voltage Defective Cell Group Failure...")
    base_hw = generator.generate_drive(
        duration_minutes=25.0,
        ambient_temp_c=18.0,
        initial_12v_battery_v=12.5,
    )
    drive_hw, _ = injector.inject_cell_imbalance_failure(
        base_hw,
        degraded_cell_resistance_increase_ohm=0.0022,
        capacity_fade_pct=95.0,
    )
    csv_b = generator.export_forscan_csv(
        drive_hw,
        raw_dir / "drive_20261115_hv_cell_failure.csv",
        delimiter=";",
        two_line_header=True,
    )

    run_pipeline_on_file(csv_b, "hv_cell_group_degradation", parser, aligner, builder, storage, rules, ml)

    # Scenario C: Healthy warm baseline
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
