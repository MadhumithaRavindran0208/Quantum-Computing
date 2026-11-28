#!/usr/bin/env bash
# ==============================================================
# Launching QuantumFlow Analytical Dashboard (Streamlit)
# CIT - IBM Qiskit Fall Fest 2026
# Linux / macOS Shell Launcher
# ==============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=============================================================="
echo " Starting QuantumFlow Analytical Dashboard"
echo " CIT – IBM Qiskit Fall Fest 2026"
echo " Directory: $SCRIPT_DIR"
echo "=============================================================="

# Check if streamlit is available
if ! command -v streamlit &> /dev/null; then
    if python3 -m streamlit --version &> /dev/null; then
        python3 -m streamlit run app.py
    elif python -m streamlit --version &> /dev/null; then
        python -m streamlit run app.py
    else
        echo "Error: Streamlit is not installed. Please run: pip install -r requirements.txt"
        exit 1
    fi
else
    streamlit run app.py
fi
