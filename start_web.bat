@echo off
cd /d "%~dp0"
set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 set "PY_EXE=python"
)

if "%PY_EXE%"=="" (
    echo [Error] Python environment not found. Create .venv and run: pip install -r requirements.txt ^&^& pip install -e .
    pause
    exit /b 1
)

"%PY_EXE%" -c "import medvision_guard, fastapi, uvicorn" >nul 2>nul
if not %errorlevel%==0 (
    echo [Error] Dependencies not installed in %PY_EXE%. Run: pip install -r requirements.txt ^&^& pip install -e .
    pause
    exit /b 1
)

echo Starting MedVision-Guard Web Workbench at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
"%PY_EXE%" -m medvision_guard.cli serve --host 127.0.0.1 --port 8000
pause
