#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
  PY_EXE=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_EXE="python3"
elif command -v python >/dev/null 2>&1; then
  PY_EXE="python"
else
  echo "[Error] Python not found. Please install Python 3.10+ and project requirements."
  exit 1
fi

if ! "$PY_EXE" -c "import medvision_guard, fastapi, uvicorn" >/dev/null 2>&1; then
  echo "[Error] Dependencies missing in $PY_EXE. Run: pip install -r requirements.txt && pip install -e ."
  exit 1
fi

echo "Starting MedVision-Guard Web Workbench at http://127.0.0.1:8000 ..."
if command -v open >/dev/null 2>&1; then
  (sleep 2 && open "http://127.0.0.1:8000") &
elif command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://127.0.0.1:8000") &
fi

exec "$PY_EXE" -m medvision_guard.cli serve --host 127.0.0.1 --port 8000
