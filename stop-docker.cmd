@echo off
setlocal
cd /d "%~dp0"
docker compose stop
if errorlevel 1 (
  pause
  exit /b 1
)
echo Frontend and backend stopped. Files in data are preserved.
