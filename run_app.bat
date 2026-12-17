@echo off
REM ==== CSG Skin Lesion prototype - Windows launcher ====
cd /d "%~dp0"
where python >nul 2>nul || (echo Python not found. Install Python 3.10-3.13 from python.org and tick "Add to PATH". & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv || (echo Failed to create venv & pause & exit /b 1)
)
if not exist ".venv\installed.ok" (
    echo [2/3] Installing packages - first run only, takes a few minutes...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Package install failed & pause & exit /b 1)
    echo ok> ".venv\installed.ok"
)
echo [3/3] Starting app - your browser will open at http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app.py
pause
