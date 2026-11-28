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

PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON_CMD="python"
fi

$PYTHON_CMD run_benchmark.py --scenario all "$@"

echo ""
echo "Benchmark execution finished successfully."
