# Hybrid Battery Fault Isolator

Hybrid Battery Fault Isolator is a diagnostic tool that Reads timestamped multi-module sensor telemetry from hybrid vehicles and pairs deterministic rules with a supervised multi-class RandomForestClassifier to estimate the condition of the high-voltage battery pack and 12V battery into one of four categories:

- **Normal Operating Condition**
- **Weak 12V Battery at Startup**
- **Minor Imbalance Detected / Early Degradation**
- **Severe Imbalance Detected / Evident Degradation**

High-voltage battery imbalances occur when individual cells or series-connected cell groups develop unequal voltage, state of charge (SoC), internal resistance, or capacity over time. While detection thresholds and diagnostic trouble codes vary by manufacturer, hybrid and electric vehicles are more sensitive than conventional gas vehicles to cold weather, extreme heat, and a weak 12V battery—all of which can influence fault readings. Standard OBD-II scanners only capture a static snapshot or display a trouble code; they cannot show how voltages, current, and temperatures behaved before and after the event to isolate the root cause.

The included configuration (`config/vehicle_profile.json` and `config/pid_schema.json`) is set up for a **2022 Ford Escape Hybrid**; other hybrid models require a different vehicle profile and PID mapping.

## Pipeline

The software processes multi-module telemetry exported as CSV files through a 6-stage pipeline:

1. **Raw Input Reader:** Reads timestamped telemetry exported as CSV files (such as FORScan logs) and filters out dropped frames or bus timeouts.
2. **Schema & Unit Mapper:** Maps module-specific Parameter IDs (PIDs) and units to standardized feature names and consistent units.
3. **Time-Grid Aligner:** Aligns asynchronous readings from different vehicle modules onto a shared 250 ms timeline using bounded forward-filling.
4. **Physics Feature Calculator:** Computes diagnostic features including cell-group voltage spread, dynamic internal resistance, thermal gradients, and 12V startup sag.
5. **Partitioned Parquet Storage:** Saves processed telemetry sessions as compressed Parquet files for fast retrieval and later review.
6. **Diagnostic Engine:** Applies deterministic threshold checks alongside a trained Random Forest classifier (with SHAP feature attribution) to classify the session into one of the four diagnostic categories.

## QuickStart & Demo

### Run with Docker (Recommended)

1. Open **Docker Desktop** and wait for the engine to finish starting.
2. Open the project folder and double-click `start-docker.cmd` to build and start the app and open the dashboard. The first build may take a few minutes.
3. Try the built-in simulated drives without a vehicle or OBD-II adapter: click **Healthy Warm Drive** for a baseline, then compare it with **20°F Cold Morning (-6°C)** or **HV Cell Failure**.
4. To analyze your own FORScan CSV export, click **Upload CSV**.

If the dashboard does not open automatically, visit `http://127.0.0.1:5173`. FastAPI documentation is available at `http://127.0.0.1:8000/docs`. To stop the app on Windows, double-click `stop-docker.cmd`.

To run from a terminal without the Windows scripts:

```bash
docker compose up -d --build --wait
```

To stop the containers:

```bash
docker compose down
```

### Run Locally (Python)

```bash
pip install -r requirements.txt
python run_server.py
```

The local server serves the app at `http://127.0.0.1:8000`. To run the automated test suite:

```bash
python -m pytest -v
```

## Scope & Notes

The built-in demo scenarios use simulated drive cycles, and the classifier is trained on synthetic fault scenarios. Diagnostic outputs are intended to help interpret telemetry logs—not to confirm hardware failure or replace manufacturer diagnostic procedures.
