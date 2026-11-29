# ⚡ Hybrid Battery Fault Isolator (`open-hev-diagnostics`)

> **Diagnostic software tool that reads multi-module time-series sensor telemetry from hybrid electric vehicles (voltages, currents, temperatures, and vehicle speed) to isolate harmless cold-weather electrochemistry and weak 12V auxiliary brownouts from expensive high-voltage battery pack failures.**

---

## 🎯 The Engineering Problem: Why Standard Scanners Fall Short

A conventional OBD-II code reader only captures a **static snapshot** when a threshold is breached (for example, throwing `P0A1F` on the Battery Energy Control Module or `U0111` communication loss). It cannot answer the fundamental question:
> *Is an individual high-voltage cell group actually degraded, or did freezing winter temperatures temporarily slow down battery chemistry while a tired 12V auxiliary battery caused an ECU brownout during wake-up?*

### Real-World Context: Ford Escape Hybrid Recall 23S33
In modern power-split hybrids (such as the 2020–2024 Ford Escape Hybrid, Maverick Hybrid, and Fusion Hybrid), the **12V AGM battery** powers the microcontrollers of the Battery Energy Control Module (BECM) and Powertrain Control Module (PCM). During cold-weather key-on boot before the high-voltage DC-DC converter engages, wake-up inrush current can pull a weak 12V battery below **11.5 V** (or critical **10.5 V**). This triggers transient CAN communication faults, false BECM internal errors (`P0A1F`), or sudden "Stop Safely Now" shutdowns ([Ford Recall 23S33](https://www.ford.com/support/campaign-details/23S33/)). 

Meanwhile, high-voltage lithium-ion cells experience elevated internal resistance at sub-zero temperatures ($-6^\circ\text{C} / 20^\circ\text{F}$), causing normal, symmetrical voltage sags under acceleration that completely disappear once the pack warms up. **Replacing an entire $4,000+ HV pack when only a $180 12V battery is weak is an all-too-common misdiagnosis.**

---

## 🔬 Architectural Pipeline Overview

```mermaid
flowchart LR
    A["1. Raw Input Reader\n(FORScan CSV / USB)"] --> B["2. Schema Mapper\n(pid_schema.json)"]
    B --> C["3. Time-Grid Aligner\n(250ms sync + bounded ffill)"]
    C --> D["4. Feature Calculator\n(Cell dV, R_int, soak)"]
    D --> E["5. Parquet Storage\n(Session time-series)"]
    E --> F["6. Diagnostic Engine\n(Rules + ML + SHAP)"]
```

### Stage 1: Raw Input Reader (`forscan_parser.py` / `live_obd_stream.py`)
- Automatically sniffs delimiters (`;` vs `,`) and two-line FORScan headers (Row 0: PID names, Row 1: units like `(sec)`, `(V)`, `(A)`).
- Strips dropped frames, sensor noise, or CAN bus communication timeouts (`---`, `ERR`).
- Includes USB serial poller interface for real-time live data streaming.

### Stage 2: Schema & Unit Mapper (`pid_schema.json`)
- Maps verbose module-prefixed column names (`BECM.V_CELL_MAX`, `PCM.AAT`, `BCM.BATT_V`) into standardized `snake_case` features.
- Converts non-SI units ($^\circ\text{F} \rightarrow ^\circ\text{C}$, $\text{mph} \rightarrow \text{km/h}$, $\text{mV} \rightarrow \text{V}$) and enforces physical sanity boundaries.

### Stage 3: Time-Grid Aligner (`time_aligner.py` / `resampler.py`)
- Resamples staggered multi-module timestamps onto a uniform **250 ms (4 Hz) clock grid**.
- Uses **strict, bounded forward-filling (default 1.0s, max 1.5s)** across independent PIDs to smoothly align asynchronous CAN bus frames without falsely stretching transient current spikes across USB adapter polling stutters.

### Stage 4: Physics Feature Calculator (`feature_builder.py`)
- **Cell Voltage Spread ($\Delta V$):** $(V_{\text{cell\_max}} - V_{\text{cell\_min}}) \times 1000$ in $\text{mV}$. Identifies weak or high-impedance cell groups.
- **Dynamic Internal Resistance ($R_{\text{int}}$):** Rolling $\left|\frac{\Delta V_{\text{pack}}}{\Delta I_{\text{pack}}}\right| \times 1000$ in $\text{m}\Omega$ during load transients ($|\Delta I| \ge 5\text{A}$).
- **Thermal Soak & Gradients:** $T_{\text{pack}} - T_{\text{ambient}}$ and $T_{\text{cabin}} - T_{\text{ambient}}$ tracking thermal recovery.
- **Drive Phase Classification:** Automatically labels operating regimes (`COLD_START_WAKEUP`, `IDLE_STOP`, `REGEN_BRAKING`, `ACCEL_LOAD`, `CRUISE`).

### Stage 5: Partitioned Parquet Storage (`storage_manager.py`)
- Saves sessions as snappy-compressed `.parquet` files with embedded PyArrow metadata sidecars (start/end temperatures, min 12V dip, max cell delta, fault flags).
- Enables sub-second retrieval across 30+ days of driving data.

### Stage 6: Diagnostic Engine (`rule_evaluator.py`, `ml_isolator.py`, `report_generator.py`)
- **Deterministic Rules:** Evaluates 11.5 V / 10.5 V stability floors, 60 mV DTC threshold, 100 mV critical threshold, contactor integrity.
- **ML Root-Cause Classifier:** Temperature-conditioned ensemble classifier outputting calibrated probability distributions across 4 diagnostic hypotheses.
- **SHAP Feature Attribution:** Explains *why* the model predicted a root cause by quantifying the exact impact of each physical signal.

---

## 📊 Coordinated FORScan Modules & PIDs (4 Core Modules, ~16 PIDs)

By focusing on 4 core modules, the OBD-II adapter minimizes CAN header switching latency, maintaining a fast **3–5 Hz recording rate**:

| Module | Standard PID | Feature Name | Description |
| :--- | :--- | :--- | :--- |
| **BECM** | `V_CELL_MAX` | `hv_cell_v_max` | Maximum individual Li-ion cell voltage (V) |
| **BECM** | `V_CELL_MIN` | `hv_cell_v_min` | Minimum individual Li-ion cell voltage (V) |
| **BECM** | `VBAT` | `hv_pack_v` | Total high-voltage pack voltage (nominal 222.0 V) |
| **BECM** | `IBAT` | `hv_pack_current_a` | Pack current (+discharge, -regen) |
| **BECM** | `BAT_TEMP` | `hv_pack_temp_c` | Battery core temperature (°C) |
| **BECM** | `SOC` | `hv_soc_pct` | Battery displayed state of charge (%) |
| **BECM** | `CONTACTOR_STAT`| `hv_contactor_status` | System Main Relay / Contactor state |
| **PCM** | `AAT` | `ambient_temp_c` | Ambient outside air temperature (°C) |
| **PCM** | `RPM` | `engine_rpm` | Atkinson-cycle engine rotational speed |
| **PCM** | `VS` | `vehicle_speed_kmh` | Ground speed (km/h) |
| **PCM** | `APP` | `accel_pedal_pct` | Accelerator pedal position (%) |
| **PCM** | `BPA` | `brake_active` | Brake pedal switch flag |
| **BCM** | `BATT_V` | `v_12v_battery` | Low-voltage 12V accessory battery voltage (V) |
| **BCM** | `IGN_STATUS` | `ignition_state` | Power Mode (Off, Acc, Run, Ready) |
| **DCDC** | `OUT_V` | `dcdc_out_v` | High-to-low DC-DC converter output voltage (V) |
| **DCDC** | `OUT_CUR` | `dcdc_out_current_a` | DC-DC converter output current to 12V bus (A) |
| **DATC** | `CABIN_TEMP` | `cabin_temp_c` | Interior cabin air temperature (°C) |

---

## FORScan log-format update

The local project includes the `Batery-master-updated.zip` parser and pipeline updates while retaining the separate FastAPI/React frontend and Docker setup.

- Supports single-line, semicolon-delimited exports with inline units such as `time(ms)`, `V_BATT_BCM(V)`, and `BATT_CHAR [SOC](%)`.
- Converts timestamps from milliseconds to seconds, treats `-` as missing data, and preserves module state strings such as `Enable` / `Disable` and `POWRPCK_STATE`. Timestamps are explicitly stored as float64 so whole-second `Time(s)` logs also align correctly; regression tests cover both parser alignment and API upload.
- Adds the newer BCM, DCDC, BECM, and PCM PID aliases and falls back to `HEV_BAT_VAR_V` for the cell-spread feature when max/min cell readings are unavailable.
- Imports the vehicle profile defaults of 222 V and 60 series cells. The synthetic generator and fault injectors are calibrated to this 60-cell, 222V architecture.
- Includes dynamic load filtering on cell variance (`HEV_BAT_VAR_V`): steady-state measurements (|I| <= 5A) are checked against the Ford 60 mV DTC and 100 mV critical limits, while dynamic transient spikes (|I| > 5A) under heavy acceleration/regen have widened thresholds (up to 300 mV) to prevent false positives on healthy battery packs.

Use **Upload CSV** after running `start-docker.cmd` to load the log. Existing saved sessions are not automatically reprocessed by a code update; upload the source again to use the new parser. Original data files were preserved.

## 🚀 Quickstart & Demo

### Docker Desktop: separate frontend and backend (Windows)

Open Docker Desktop and wait until the engine is running. In this project folder:

- Double-click **`start-docker.cmd`** to build/start both services, wait for their health checks, and open the dashboard.
- Double-click **`stop-docker.cmd`** to stop both services without deleting your data.
- Double-click **`logs-docker.cmd`** to view live logs (Ctrl+C closes the log viewer, not the app).

| Service | Address |
| --- | --- |
| Built React/Vite frontend, served by Nginx | http://127.0.0.1:5173 |
| FastAPI backend / Swagger docs | http://127.0.0.1:8000/docs |
| Backend health, including model readiness | http://127.0.0.1:8000/api/health |

Both ports bind only to this computer. Containers use `restart: "no"`, so they do not automatically restart when Docker Desktop starts. In Docker Desktop, the project is named **`hybrid-battery-fault-isolator`**, with independently controllable `frontend` and `backend` containers.

Equivalent PowerShell commands, run from this folder:

```powershell
docker compose up -d --build --wait --wait-timeout 240
docker compose ps
docker compose logs -f --tail 100
docker compose stop
```

The frontend uses a production build, not a hot-reload development server. `/api/*` requests are forwarded internally to the backend. This frontend does not require browser CDN scripts. To apply source changes, run `start-docker.cmd` again, or `docker compose up -d --build --wait`.

**Unified Architecture:** The production Vite React frontend natively includes all four interactive telemetry charts (12V auxiliary transient with 11.5V stability floor, cell spread with 60 mV limit & current load overlay, battery pack temperature warming curve, and dynamic internal resistance with 320 mΩ limit) powered by local Chart.js without requiring external CDN scripts.

**Environment Parity (.env):** Using `docker-compose.yml`, the application supports seamless environment parity between local offline testing and cloud VPS deployment (DigitalOcean, AWS, Linode) simply by swapping `.env`:
- Local offline laptop: `BIND_IP=127.0.0.1`, `FRONTEND_PORT=5173`, `BACKEND_PORT=8000`
- Cloud VPS / Public host: `BIND_IP=0.0.0.0`, `FRONTEND_PORT=80`, `BACKEND_PORT=8000`

**Development-only security:** the existing backend allows unrestricted CORS and has no API authentication. The Docker ports are limited to loopback, but that is not a substitute for an origin allowlist. Do not expose either service to a LAN or the internet without addressing authentication and CORS first.

**Persistence:** `./data` is bind-mounted into `/app/data`. Existing sessions are available immediately; uploads and generated sessions remain in your project folder after stopping, rebuilding, or removing containers. Do not delete `data` to troubleshoot startup. No separate database is required.

**Independent service controls:**

```powershell
docker compose stop frontend
docker compose start frontend
docker compose stop backend
docker compose start backend
```

Stopping the backend leaves the frontend container running, but diagnostic requests cannot work until the backend is healthy again. If a port is already in use, stop the other app or edit only the host-side port in `docker-compose.yml` and update the browser address/start script to match.

**Containerized automated tests** (isolated from your host `data` directory):

```powershell
docker build --target test -t hybrid-battery-fault-isolator-tests .
docker run --rm hybrid-battery-fault-isolator-tests
```

The first build needs internet access to download images and dependencies. Subsequent launches reuse cached layers. Physical USB/OBD adapter access is not configured as a Docker service; these containers run the web UI, uploads, simulations, and diagnostic API.

### Native Python setup (without Docker)

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/mario/open-hev-diagnostics.git
cd "Hybrid Battery Fault Isolator"
pip install -r requirements.txt
```

### 2. Launch the FastAPI Backend
Starts the FastAPI REST API on `http://127.0.0.1:8000` (Swagger UI at `/docs`):
```bash
python run_server.py
```

### 3. Run the Command-Line Demo
Executes simulation, raw FORScan CSV parsing, 250ms alignment, feature calculation, Parquet export, deterministic rule checks, and ML + SHAP diagnosis:
```bash
python run_demo.py
```

### 4. Run the Automated Test Suite
```bash
python -m pytest -v
```

---

## 💻 Frontend (React + Vite)

- **Standalone React + Vite Project:** Located in [`frontend/`](file:///C:/Users/Mario/Desktop/Projects/Hybrid%20Battery%20Fault%20Isolator/frontend). To run a local Vite development server with Hot Module Reloading (HMR) against the FastAPI backend:
  ```bash
  cd frontend
  npm install
  npm run dev
  ```
  Requests to `/api/*` automatically proxy to the FastAPI backend at `http://127.0.0.1:8000`.

---

## 📈 Example App Output

```text
======================================================================
Diagnosis: 85% Probable — Cold-Weather 12V BMS Wake-Up Drop & Normal Cold HV Impedance
12V System (BCM): Dropped to 11.1 V during key-on startup before the DC-DC converter engaged (below the 11.5 V stability floor, causing temporary module communication glitches).
High-Voltage Pack (BECM): Healthy. Initial voltage sag at -6 °C disappeared once internal pack temperature warmed to +11 °C, with cell voltage spread (ΔV) holding steady at 17 mV (fault threshold is more than 60 mV).
======================================================================
Probability Breakdown:
  - Cold-Weather 12V BMS Wake-Up Drop & Normal Cold HV Impedance: 84.5%
  - High-Voltage Battery Pack Cell Group Failure / Severe Imbalance: 13.0%
  - Normal Cold-Weather High-Voltage Battery Impedance: 2.5%
  - Normal Operating Condition (All Systems Healthy): 0.0%

Top Contributing Physics Signals (SHAP Attribution):
  - min_12v_startup_v: 11.1 V (SHAP Impact: +0.370, supports)
  - start_pack_temp_c: -6.0 °C (SHAP Impact: +0.061, supports)
  - max_resistance_mohm: 529 mΩ (SHAP Impact: +0.045, supports)
======================================================================
```

---

## 📂 Repository File Layout

```
Hybrid Battery Fault Isolator/
├── config/
│   ├── vehicle_profile.json       # 2022 Escape Hybrid battery specs, AGM thresholds, recall data
│   └── pid_schema.json            # Module PID mapping, alias table, and physical limits
├── src/
│   ├── ingestion/
│   │   ├── forscan_parser.py      # Stage 1 & 2: Cleans FORScan CSVs, handles delimiters & 2-line headers
│   │   ├── csv_ingestor.py        # Stage 1 alias
│   │   ├── live_obd_stream.py     # Stage 1 USB: Serial polling interface & Mock OBD generator
│   │   ├── usb_poller.py          # Stage 1 USB alias
│   │   ├── time_aligner.py        # Stage 3: Resamples onto uniform 250ms grid with bounded ffill
│   │   ├── resampler.py           # Stage 3 alias
│   │   ├── feature_builder.py     # Stage 4: Cell ΔV, internal resistance R_int, thermal gradients
│   │   ├── feature_engineering.py # Stage 4 alias
│   │   └── storage_manager.py     # Stage 5: Compressed Parquet persistence with session metadata
│   ├── simulation/
│   │   ├── drive_generator.py     # Realistic HEV drive cycle synthesizer (e-CVT, thermal inertia)
│   │   └── fault_injector.py      # Injects 12V dips, cold impedance sags, and cell failures
│   ├── diagnostics/
│   │   ├── rule_evaluator.py      # Stage 6: Deterministic safety-threshold & contactor checks
│   │   ├── ml_isolator.py         # Stage 6: Temp-conditioned classifier with SHAP attribution
│   │   └── report_generator.py    # Formats executive diagnostic reports
│   └── api/
│       └── main.py                # FastAPI backend REST API
├── frontend/                      # Vite React + Chart.js dashboard
├── data/
│   ├── raw_csv/                   # Raw FORScan CSV drive logs
│   ├── processed_parquet/         # Aligned & featured drive Parquet files
│   └── synthetic_faults/          # Injected fault benchmarks
├── tests/
│   ├── test_ingestion.py          # Tests for parsing, alignment, and storage
│   ├── test_physics_features.py   # Tests for cell ΔV, R_int, and drive phases
│   └── test_diagnostics.py        # Tests for 12V brownout and ML fault isolation
├── run_demo.py                    # Complete end-to-end demo runner
├── requirements.txt               # Project dependencies
├── pyproject.toml                 # Package definition
└── README.md                      # Documentation
```

