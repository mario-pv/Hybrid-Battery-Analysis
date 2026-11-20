"""FastAPI Server Launcher for Hybrid Battery Fault Isolator.

Runs the backend REST API and serves the embedded React single-page frontend.

Usage:
    python run_server.py
    # Then open http://127.0.0.1:8000 in your browser
"""

from pathlib import Path
import sys
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    print("=" * 70)
    print("⚡ Starting Hybrid Battery Fault Isolator (FastAPI + React)")
    print("   Open in browser: http://127.0.0.1:8000")
    print("   API Docs:        http://127.0.0.1:8000/docs")
    print("=" * 70)
    uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000, reload=True)
