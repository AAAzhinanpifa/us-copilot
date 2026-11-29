@echo off
setlocal
cd /d "%~dp0"
if not exist "runtime\python.exe" (
  echo [US-Copilot] Missing bundled Python: runtime\python.exe
  echo Please unzip the complete package before launching.
  pause
  exit /b 1
)
"runtime\python.exe" "app\scripts\review_app.py" --workspace "%~dp0workspace"
if errorlevel 1 (
  echo.
  echo [US-Copilot] Failed to start. See the message above.
  pause
)
