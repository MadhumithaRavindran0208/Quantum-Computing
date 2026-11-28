@echo off
echo ==============================================================
echo Launching QuantumFlow Analytical Dashboard (Streamlit)
echo CIT - IBM Qiskit Fall Fest 2026
echo ==============================================================
cd /d "%~dp0"
streamlit run app.py
pause
