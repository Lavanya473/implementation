@echo off
REM Optional: switch to the NVIDIA-GPU build of PyTorch (run AFTER run_app.bat has run once).
REM Needs an NVIDIA GPU with a recent driver. CPU works without this.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run run_app.bat first. & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip uninstall -y torch
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
".venv\Scripts\python.exe" -c "import torch; print('CUDA available:', torch.cuda.is_available())"
pause
