@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [Error] .venv not found. Please install dependencies first.
    pause
    exit /b 1
)
echo Starting MedVision-Guard Web Workbench at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" -m medvision_guard.cli serve --host 127.0.0.1 --port 8000
pause
