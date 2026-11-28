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

# Detect available python binary
PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    if command -v python &> /dev/null; then
        PYTHON_CMD="python"
    else
        echo "[ERROR] Python 3 was not found in PATH."
        echo "Please install Python 3.10+ and try again."
        exit 1
    fi
fi

# Pre-flight installation check
echo "Verifying virtual environment dependencies using $PYTHON_CMD..."
MISSING_PKGS=()
if ! $PYTHON_CMD -c "import streamlit" &> /dev/null; then
    MISSING_PKGS+=("streamlit")
fi
if ! $PYTHON_CMD -c "import qiskit" &> /dev/null; then
    MISSING_PKGS+=("qiskit")
fi
if ! $PYTHON_CMD -c "import networkx" &> /dev/null; then
    MISSING_PKGS+=("networkx")
fi

if [ ${#MISSING_PKGS[@]} -ne 0 ]; then
    echo ""
    echo "=============================================================="
    echo " [ERROR] Missing required packages: ${MISSING_PKGS[*]}"
    echo "=============================================================="
    echo " QuantumFlow requires these packages to launch the dashboard."
    echo " Please install them in your active virtual environment:"
    echo "     pip install -r requirements.txt"
    echo "=============================================================="
    exit 1
fi

echo "All required dashboard dependencies are installed."
echo "Launching Streamlit application..."
$PYTHON_CMD -m streamlit run app.py "$@"
