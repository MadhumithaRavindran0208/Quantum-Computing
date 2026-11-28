#!/usr/bin/env bash
# ==============================================================
# Running QuantumFlow Comparative Benchmarks
# CIT - IBM Qiskit Fall Fest 2026
# Linux / macOS Shell Launcher
# ==============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

echo "=============================================================="
echo " Running QuantumFlow Benchmark Suite"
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
if ! $PYTHON_CMD -c "import qiskit" &> /dev/null; then
    MISSING_PKGS+=("qiskit")
fi
if ! $PYTHON_CMD -c "import scipy" &> /dev/null; then
    MISSING_PKGS+=("scipy")
fi
if ! $PYTHON_CMD -c "import numpy" &> /dev/null; then
    MISSING_PKGS+=("numpy")
fi
if ! $PYTHON_CMD -c "import networkx" &> /dev/null; then
    MISSING_PKGS+=("networkx")
fi

if [ ${#MISSING_PKGS[@]} -ne 0 ]; then
    echo ""
    echo "=============================================================="
    echo " [ERROR] Missing required packages: ${MISSING_PKGS[*]}"
    echo "=============================================================="
    echo " The benchmark suite requires these packages to execute."
    echo " Please install them in your active virtual environment:"
    echo "     pip install -r requirements.txt"
    echo "=============================================================="
    exit 1
fi

echo "All required benchmark dependencies are installed."
echo "Executing benchmark suite..."
$PYTHON_CMD run_benchmark.py "$@"

echo ""
echo "Benchmark execution finished successfully."
