# Hybrid Battery Fault Isolator - Frontend

This directory contains the standalone React (Vite + Tailwind CSS) project structure for when you want to expand and finalize the frontend.

## 🚀 Running the UI Right Now (Zero-Setup Mode)

You do **not** need Node or npm to run the React UI today. The FastAPI backend serves the React application directly via CDN at `http://127.0.0.1:8000`:

```bash
python run_server.py
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

---

## 🛠️ Standalone Vite Dev Server (When you finish the frontend)

If you have Node.js installed later and want to use the full Vite toolchain with Hot Module Reloading (HMR):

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
