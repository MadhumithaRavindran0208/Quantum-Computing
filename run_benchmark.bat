@echo off
setlocal
cd /d "%~dp0"
set PYTHONPATH=%~dp0;%PYTHONPATH%

echo ==============================================================
echo  Running QuantumFlow Benchmark Suite
echo  CIT - IBM Qiskit Fall Fest 2026
echo ==============================================================

python -c "import qiskit, scipy, numpy, networkx" 2>nul
if errorlevel 1 (
    echo.
    echo ==============================================================
    echo  [ERROR] Required dependencies are missing in your environment!
    echo ==============================================================
    echo  Please activate your virtual environment or run:
    echo      pip install -r requirements.txt
    echo ==============================================================
    echo.
    pause
    exit /b 1
)

python run_benchmark.py %*
pause
