"""Hybrid Battery Fault Isolator - Interactive Diagnostic Dashboard.

Interactive web application to inspect FORScan drive logs, simulate
cold-weather transients, inject mock hardware faults, and view
real-time root-cause diagnostic reports with SHAP explanations.
"""

from __future__ import annotations

import io
from pathlib import Path
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src.diagnostics.ml_isolator import MLFaultIsolator
from src.diagnostics.report_generator import DiagnosticReportGenerator
from src.diagnostics.rule_evaluator import RuleEvaluator
from src.ingestion.feature_builder import PhysicsFeatureBuilder
from src.ingestion.forscan_parser import FORScanParser
from src.ingestion.storage_manager import StorageManager
from src.ingestion.time_aligner import TimeGridAligner
from src.simulation.drive_generator import DriveGenerator
from src.simulation.fault_injector import FaultInjector

# Streamlit Page Setup
st.set_page_config(
    page_title="Hybrid Battery Fault Isolator | HEV Diagnostics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .report-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .status-badge-healthy {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-warning {
        background-color: #FEF9C3;
        color: #854D0E;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-fault {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline_components():
    """Initializes and caches pipeline objects."""
    parser = FORScanParser()
    aligner = TimeGridAligner()
    builder = PhysicsFeatureBuilder()
    storage = StorageManager()
    rules = RuleEvaluator()
    ml = MLFaultIsolator()
    generator = DriveGenerator()
    injector = FaultInjector()
    return parser, aligner, builder, storage, rules, ml, generator, injector


parser, aligner, builder, storage, rules, ml, generator, injector = get_pipeline_components()

# -------------------------------------------------------------
# Sidebar Configuration & Data Source Selection
# -------------------------------------------------------------
st.sidebar.image("https://img.icons8.com/color/96/000000/car-battery.png", width=64)
st.sidebar.title("HEV Fault Isolator")
st.sidebar.caption("2022 Ford Escape SE Hybrid | 1.1 kWh Pack")

data_source = st.sidebar.radio(
    "Data Source Mode",
    [
        "Demo Preset: 20°F Morning (-6°C Cold Start)",
        "Demo Preset: Weak Cell Hardware Failure",
        "Demo Preset: Mild Warm Healthy Drive",
        "Upload Raw FORScan .CSV",
        "Live Synthetic Drive Builder",
    ],
)

selected_fault_override = st.sidebar.selectbox(
    "Fault Injection Test Bench",
    [
        "None (Use Source File/Preset)",
        "Force 12V Wake-Up Brownout (11.1V Dip)",
        "Force Normal Cold-Soak Impedance (-6°C)",
        "Force HV Cell Degradation (Weak Cell > 60mV)",
        "Force Combined Cold 12V Dip + Cold HV Impedance",
    ],
)

# Process drive based on selection
raw_df: pd.DataFrame
session_name = "Session"

if data_source == "Demo Preset: 20°F Morning (-6°C Cold Start)":
    session_name = "Cold_Morning_20F_BMS_Wakeup"
    base_drive = generator.generate_drive(duration_minutes=25.0, ambient_temp_c=-6.0, initial_12v_battery_v=12.1)
    raw_df, _ = injector.inject_combined_cold_and_12v(base_drive, ambient_c=-6.0, dip_voltage_v=11.1)

elif data_source == "Demo Preset: Weak Cell Hardware Failure":
    session_name = "HV_Cell_Group_Degradation"
    base_drive = generator.generate_drive(duration_minutes=20.0, ambient_temp_c=18.0, initial_12v_battery_v=12.5)
    raw_df, _ = injector.inject_cell_imbalance_failure(base_drive, degraded_cell_resistance_increase_ohm=0.030)

elif data_source == "Demo Preset: Mild Warm Healthy Drive":
    session_name = "Healthy_Warm_Drive_22C"
    raw_df = generator.generate_drive(duration_minutes=20.0, ambient_temp_c=22.0, initial_12v_battery_v=12.6)

elif data_source == "Upload Raw FORScan .CSV":
    session_name = "Uploaded_FORScan_Log"
    uploaded_file = st.sidebar.file_uploader("Choose FORScan CSV Export", type=["csv", "txt"])
    if uploaded_file is not None:
        # Save temp file for parser
        temp_csv = PROJECT_ROOT / "data" / "raw_csv" / "temp_upload.csv"
        temp_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(temp_csv, "wb") as f:
            f.write(uploaded_file.getbuffer())
        raw_df = parser.parse_file(temp_csv)
    else:
        st.info("Please upload a FORScan .CSV file from the sidebar, or switch to a Demo Preset.")
        st.stop()

else:  # Live Synthetic Drive Builder
    session_name = "Synthetic_Custom_Drive"
    sim_dur = st.sidebar.slider("Duration (minutes)", 5.0, 60.0, 20.0, 5.0)
    sim_amb = st.sidebar.slider("Ambient Temp (°C)", -20.0, 40.0, -6.0, 1.0)
    sim_12v = st.sidebar.slider("Initial 12V Battery (V)", 11.0, 12.8, 12.2, 0.1)
    raw_df = generator.generate_drive(duration_minutes=sim_dur, ambient_temp_c=sim_amb, initial_12v_battery_v=sim_12v)

# Apply fault override if requested
if selected_fault_override == "Force 12V Wake-Up Brownout (11.1V Dip)":
    raw_df, _ = injector.inject_12v_wakeup_brownout(raw_df, dip_voltage_v=11.1)
elif selected_fault_override == "Force Normal Cold-Soak Impedance (-6°C)":
    raw_df, _ = injector.inject_cold_soak_sag(raw_df, start_ambient_c=-6.0)
elif selected_fault_override == "Force HV Cell Degradation (Weak Cell > 60mV)":
    raw_df, _ = injector.inject_cell_imbalance_failure(raw_df, degraded_cell_resistance_increase_ohm=0.030)
elif selected_fault_override == "Force Combined Cold 12V Dip + Cold HV Impedance":
    raw_df, _ = injector.inject_combined_cold_and_12v(raw_df, ambient_c=-6.0, dip_voltage_v=11.1)

# Ingestion Pipeline Execution
with st.spinner("Processing time-grid alignment (250 ms) & computing physics features..."):
    aligned_df = aligner.align(raw_df)
    processed_df = builder.compute_features(aligned_df)
    rule_results = rules.evaluate(processed_df)
    ml_results = ml.predict(processed_df)
    report = DiagnosticReportGenerator.generate(rule_results, ml_results, session_id=session_name)

# -------------------------------------------------------------
# Main Dashboard UI
# -------------------------------------------------------------
st.markdown('<div class="main-header">⚡ Hybrid Battery Fault Isolator</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Separates harmless cold-weather physics & weak 12V accessory drops '
    'from expensive High-Voltage battery pack failures.</div>',
    unsafe_allow_html=True,
)

# Top KPIs Row
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
min_12v = float(processed_df["v_12v_battery"].min()) if "v_12v_battery" in processed_df.columns else 12.6
max_delta = float(processed_df["hv_cell_delta_mv"].max()) if "hv_cell_delta_mv" in processed_df.columns else 0.0
start_temp = float(processed_df["hv_pack_temp_c"].iloc[0]) if "hv_pack_temp_c" in processed_df.columns else 20.0
end_temp = float(processed_df["hv_pack_temp_c"].iloc[-1]) if "hv_pack_temp_c" in processed_df.columns else 20.0
peak_mohm = float(processed_df["hv_internal_resistance_mohm"].max()) if "hv_internal_resistance_mohm" in processed_df.columns else 120.0

kpi1.metric("Min 12V Startup Voltage", f"{min_12v:.2f} V", delta=f"{min_12v - 11.5:.2f} V vs floor", delta_color="normal" if min_12v >= 11.5 else "inverse")
kpi2.metric("Max Cell Spread (ΔV)", f"{max_delta:.1f} mV", delta=f"{60.0 - max_delta:.1f} mV margin", delta_color="normal" if max_delta < 60.0 else "inverse")
kpi3.metric("Pack Temp (Start → End)", f"{start_temp:.0f}°C → {end_temp:.0f}°C", delta=f"{end_temp - start_temp:+.1f}°C")
kpi4.metric("Peak Internal Resistance", f"{peak_mohm:.0f} mΩ", delta="Cold Impedance" if start_temp < 0 else "Warm Baseline")
kpi5.metric("Model Confidence", f"{ml_results['confidence_pct']:.0f}%", delta=ml_results["predicted_class"])

st.markdown("---")

# Executive Diagnosis Box
st.markdown("### 📋 Executive Diagnostic Report")
diag_badge = (
    '<span class="status-badge-fault">CRITICAL FAULT</span>'
    if "FAILURE" in ml_results["predicted_class"]
    else '<span class="status-badge-warning">ADVISORY / NON-CRITICAL</span>'
    if "12V" in ml_results["predicted_class"] or "COLD" in ml_results["predicted_class"]
    else '<span class="status-badge-healthy">ALL SYSTEMS HEALTHY</span>'
)

st.markdown(f"""
<div class="report-card">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.8rem;">
        <span style="font-size: 1.35rem; font-weight: 700; color: #0F172A;">
            Diagnosis: {ml_results['confidence_pct']:.0f}% Probable — {ml_results['diagnosis_label']}
        </span>
        {diag_badge}
    </div>
    <div style="font-size: 1.05rem; line-height: 1.7; color: #334155;">
        <p><strong>12V System (BCM):</strong> {rule_results['v_12v_system']['details']}</p>
        <p><strong>High-Voltage Pack (BECM):</strong> {rule_results['hv_battery_pack']['details']}</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Diagnostic Breakdown Tabs
tab_charts, tab_ml, tab_rules, tab_data = st.tabs([
    "📈 Physics & Sensor Telemetry",
    "🧠 ML Root-Cause & SHAP Attribution",
    "⚙️ ECU Rules & Recall Reference",
    "💾 Export & Raw Telemetry",
])

with tab_charts:
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.subheader("12V Auxiliary Bus Voltage (Key-On Wake-Up)")
        # Plot 12V voltage with 11.5V stability floor reference line
        chart_12v = pd.DataFrame({
            "Time (s)": processed_df["timestamp_s"],
            "12V Bus Voltage (V)": processed_df["v_12v_battery"],
            "Stability Floor (11.5V)": 11.5,
        }).set_index("Time (s)")
        st.line_chart(chart_12v.iloc[:min(len(chart_12v), 400)], color=["#2563EB", "#DC2626"])
        st.caption("First 100 seconds: Note momentary dip during key-on before DC-DC converter activates (14.2V).")

    with col_c2:
        st.subheader("High-Voltage Cell Spread (ΔV in mV)")
        chart_delta = pd.DataFrame({
            "Time (s)": processed_df["timestamp_s"],
            "Cell Delta (mV)": processed_df["hv_cell_delta_mv"],
            "DTC Fault Limit (60 mV)": 60.0,
        }).set_index("Time (s)")
        st.line_chart(chart_delta, color=["#10B981", "#EF4444"])
        st.caption("Healthy packs maintain ΔV < 25 mV. True cell degradation causes ΔV to spike > 60 mV under load.")

    col_c3, col_c4 = st.columns(2)

    with col_c3:
        st.subheader("Dynamic Pack Resistance & Pack Warming")
        chart_therm = pd.DataFrame({
            "Time (s)": processed_df["timestamp_s"],
            "HV Pack Temp (°C)": processed_df["hv_pack_temp_c"],
            "Ambient Temp (°C)": processed_df["ambient_temp_c"],
        }).set_index("Time (s)")
        st.line_chart(chart_therm, color=["#F59E0B", "#64748B"])
        st.caption("Shows thermal soak recovery: cold pack warms up as current flows through cells.")

    with col_c4:
        st.subheader("Internal Resistance (R_int in mΩ)")
        chart_res = pd.DataFrame({
            "Time (s)": processed_df["timestamp_s"],
            "Pack Resistance (mΩ)": processed_df["hv_internal_resistance_mohm"],
            "Degraded Pack Floor (320 mΩ)": 320.0,
        }).set_index("Time (s)")
        st.line_chart(chart_res, color=["#8B5CF6", "#F97316"])
        st.caption("Elevated at sub-zero temperatures (250-400 mΩ); returns to baseline (~120 mΩ) as pack warms.")

with tab_ml:
    st.subheader("Probability Distribution Across Root Causes")
    for hyp, prob in ml_results["probability_breakdown"].items():
        st.write(f"**{hyp}** ({prob:.1f}%)")
        st.progress(prob / 100.0)

    st.markdown("---")
    st.subheader("🔍 SHAP Feature Attribution (Why the model chose this diagnosis)")
    st.write("Top physical signals influencing the machine learning model's confidence:")
    shap_df = pd.DataFrame(ml_results["shap_attribution"])
    shap_df.columns = ["Feature", "Observed Value", "SHAP Impact", "Attribution"]
    st.dataframe(shap_df, use_container_width=True)

with tab_rules:
    st.subheader("Deterministic Vehicle Profiling Checks")
    st.write(f"**Vehicle Profile:** 2022 Ford Escape SE Hybrid (Recall 23S33 & TSB 21-2290 calibrated)")

    if rule_results["findings"]:
        for f in rule_results["findings"]:
            sev_color = "🔴" if f["severity"] == "CRITICAL" else "🟡" if f["severity"] == "HIGH" else "🔵"
            st.markdown(f"{sev_color} **{f['subsystem']}** (`{f['code']}`): {f['message']}")
    else:
        st.success("✅ All deterministic safety and calibration rules passed with zero violations.")

with tab_data:
    st.subheader("Data Export & Raw Storage")
    
    # Download as Parquet
    parquet_buffer = io.BytesIO()
    processed_df.to_parquet(parquet_buffer, index=False)
    st.download_button(
        label="📥 Download Aligned Drive as .parquet",
        data=parquet_buffer.getvalue(),
        file_name=f"{session_name}_processed.parquet",
        mime="application/octet-stream",
    )

    # Download Diagnostic Report
    st.download_button(
        label="📄 Download Diagnostic Report (.md)",
        data=report["markdown"],
        file_name=f"{session_name}_diagnostic_report.md",
        mime="text/markdown",
    )

    st.write(f"Processed Rows: {len(processed_df):,} | Resample: 250 ms uniform grid")
    st.dataframe(processed_df.head(50), use_container_width=True)

