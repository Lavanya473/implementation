#!/usr/bin/env bash
# ==== CSG Skin Lesion prototype - macOS / Linux launcher ====
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -x .venv/bin/python ]; then echo "[1/3] Creating virtual environment..."; $PY -m venv .venv; fi
if [ ! -f .venv/installed.ok ]; then
  echo "[2/3] Installing packages (first run only)..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/installed.ok
fi
echo "[3/3] Starting app at http://localhost:8501"
.venv/bin/python -m streamlit run app.py
