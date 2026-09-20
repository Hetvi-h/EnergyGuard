@echo off
echo Starting EnergyGuard Backend...

cd /d "%~dp0backend"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at backend\venv\Scripts\python.exe
    echo Please create it and install requirements.txt first.
    exit /b 1
)

echo Using Python environment: venv
venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
