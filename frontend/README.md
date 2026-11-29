# Hybrid Battery Fault Isolator - Frontend

This directory contains the standalone React (Vite + Tailwind CSS) frontend.

## Docker (recommended for manual full-stack use)

From the **project root**, double-click `start-docker.cmd`, or run:

```powershell
docker compose up -d --build --wait --wait-timeout 240
```

Open http://127.0.0.1:5173. The frontend image builds with Node and serves the production bundle with Nginx; `/api/*` is proxied to the separate backend container. Tailwind and PostCSS configuration and the npm lockfile are included. Rebuild to apply source changes. Stop both services using `stop-docker.cmd` or `docker compose stop` from the root.

**Full visual parity:** this standalone React dashboard renders all KPI cards, executive diagnosis banners, root-cause probability bars, SHAP attribution tables, and all four interactive telemetry charts (12V bus voltage, HV cell spread with current overlay, pack temperature, and dynamic internal resistance) completely offline without requiring browser CDN scripts.

---

## 🛠️ Standalone Vite Dev Server (optional hot reload)

If you have Node.js installed and want to use the Vite toolchain with Hot Module Reloading (HMR), first run the backend (`python run_server.py` from the root, or `docker compose up -d backend`), then:

1. **Install dependencies:**
   ```bash
   cd frontend
   npm install
   ```

2. **Start the Vite dev server:**
   ```bash
   npm run dev
   ```
   Open **[http://localhost:5173](http://localhost:5173)**. Requests to `/api/*` are automatically proxied to the FastAPI server running on `http://127.0.0.1:8000`.

3. **Build production bundle:**
   ```bash
   npm run build
   ```
