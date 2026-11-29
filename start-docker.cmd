@echo off
setlocal
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker Desktop is not ready. Open Docker Desktop, wait for the engine, then try again.
  pause
  exit /b 1
)
docker compose up -d --build --wait --wait-timeout 240
if errorlevel 1 (
  echo Startup failed. See the logs below.
  docker compose logs --tail 80
  pause
  exit /b 1
)
echo Frontend: http://127.0.0.1:5173
echo Backend API docs: http://127.0.0.1:8000/docs
start "" "http://127.0.0.1:5173"
