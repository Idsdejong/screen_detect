@echo off
:: Setup Python virtual environment for screen-detect ML tools
:: Run from any directory — paths are relative to this script's location

cd /d "%~dp0"

echo [1/4] Creating .venv ...
python -m venv .venv
if errorlevel 1 (echo ERROR: python not found & exit /b 1)

echo [2/4] Upgrading pip ...
.venv\Scripts\python.exe -m pip install --upgrade pip

echo [3/4] Installing PyTorch ^(CUDA 12.6^) ...
.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126

echo [4/4] Installing remaining packages ...
.venv\Scripts\pip.exe install -r requirements.txt

echo.
echo Done. Activate with:  python\\.venv\\Scripts\\activate
