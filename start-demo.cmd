@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Create .venv and install requirements first. See README.md.
  pause
  exit /b 1
)
"%PY%" -m courseqa.demo --open
if errorlevel 1 pause
