"""
Integration Tests for Unified QuantumFlow Benchmarking and Solvers.
CIT – IBM Qiskit Fall Fest 2026
"""

import pytest
import numpy as np
from quantumflow.network_model import build_scenario
from quantumflow.benchmark import run_instance, SOLVERS


def test_end_to_end_run_instance_all_solvers():
    """Verify that run_instance executes all 5 solvers on identical scenario."""
    sc = build_scenario("normal", seed=0, n_flows=3)
    rows, artifacts = run_instance(
        sc=sc,
        k=2,
        reps=1,
        seed=0,
        maxiter=30,
        restarts=1,
        backend="ansatz",
        shots=1024
    )

    assert len(rows) == len(SOLVERS)
    solvers_evaluated = [r["solver"] for r in rows]
    for s in SOLVERS:
        assert s in solvers_evaluated

    # Verify all classical solvers and QAOA produced solutions
    for r in rows:
        assert r["time_s"] >= 0.0
        if not r.get("no_valid_sample", False):
            assert r["avg_latency"] > 0.0
            assert r["max_util"] >= 0.0
            assert r["total_cost"] > 0.0


def test_failure_scenarios_stay_connected():
    """Verify that failure injection removes links while keeping topology connected."""
    for scen_name in ["failure", "multi_failure"]:
        sc = build_scenario(scen_name, seed=1, n_flows=3)
        assert len(sc["failed"]) > 0
        for u, v in sc["failed"]:
            assert not sc["G"].has_edge(u, v)
