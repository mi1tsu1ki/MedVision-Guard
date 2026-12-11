@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if not errorlevel 1 set "PY_EXE=python"
)

if "%PY_EXE%"=="" (
    echo [Error] Python environment not found. Create .venv and run: pip install -r requirements.txt ^&^& pip install --no-deps -e .
    pause
    exit /b 1
)

"%PY_EXE%" -c "import medvision_guard, fastapi, uvicorn" >nul 2>nul
if errorlevel 1 (
    echo [Error] Dependencies not installed in %PY_EXE%. Run: pip install -r requirements.txt ^&^& pip install --no-deps -e .
    pause
    exit /b 1
)

if "%PORT%"=="" set "PORT=8000"

if not exist "outputs\checkpoints\*.pt" (
    echo [Notice] No .pt checkpoints found in outputs\checkpoints\.
    echo          Run: "%PY_EXE%" scripts/download_weights.py to download Release v0.1.0 weights,
    echo          or use the Experiment Benchmark Dashboard tab directly.
)

echo Starting MedVision-Guard Web Workbench at http://127.0.0.1:%PORT% ...
echo Loading Python runtime and models; the browser will open automatically once ready.
"%PY_EXE%" -m medvision_guard.cli serve --host 127.0.0.1 --port %PORT% --open
pause
