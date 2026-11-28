@echo off
echo ==============================================================
echo Running QuantumFlow Comparative Benchmarks
echo CIT - IBM Qiskit Fall Fest 2026
echo ==============================================================
cd /d "%~dp0"
python run_benchmark.py --scenario all
echo.
echo Benchmark run completed.
pause
