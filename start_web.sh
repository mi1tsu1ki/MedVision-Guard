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

PORT="${PORT:-8000}"

if ! ls outputs/checkpoints/*.pt >/dev/null 2>&1; then
  echo "[Notice] No .pt checkpoints found in outputs/checkpoints/."
  echo "         Run '$PY_EXE scripts/download_weights.py' to download Release v0.1.0 weights,"
  echo "         or open the web UI to inspect the Experiment Benchmark Dashboard directly."
fi

echo "Starting MedVision-Guard Web Workbench at http://127.0.0.1:${PORT} ..."
if command -v open >/dev/null 2>&1; then
  (sleep 2 && open "http://127.0.0.1:${PORT}") &
elif command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://127.0.0.1:${PORT}") &
fi

exec "$PY_EXE" -m medvision_guard.cli serve --host 127.0.0.1 --port "${PORT}"
