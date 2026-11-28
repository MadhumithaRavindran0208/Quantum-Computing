"""
Tests for Dual QAOA Backends: Custom Parameterized and Qiskit QAOAAnsatz.
CIT – IBM Qiskit Fall Fest 2026
"""

import pytest
import numpy as np
from quantumflow.network_model import build_scenario, candidate_paths
from quantumflow.qubo_builder import build_qubo
from quantumflow.qaoa_backends import (
    CustomQAOABackend, QiskitAnsatzBackend, get_qaoa_backend, run_qaoa
)


def test_both_backends_return_unified_qaoa_result():
    sc = build_scenario("normal", seed=0, n_flows=2)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    backend_custom = CustomQAOABackend()
    backend_ansatz = QiskitAnsatzBackend()

    res_custom = backend_custom.solve(qubo, reps=1, seed=0, maxiter=40, restarts=1)
    res_ansatz = backend_ansatz.solve(qubo, reps=1, seed=0, maxiter=40, restarts=1)

    for r in [res_custom, res_ansatz]:
        assert r.num_qubits == qubo.num_variables
        assert r.reps == 1
        assert r.circuit_depth > 0
        assert r.two_qubit_gate_count > 0
        assert r.probabilities.sum() == pytest.approx(1.0, abs=1e-5)
        assert r.execution_time_s > 0.0
        assert 0.0 <= r.valid_sample_frac <= 1.0


def test_qaoa_ansatz_restarts_improve_or_maintain_energy():
    sc = build_scenario("normal", seed=1, n_flows=3)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    # 1 restart vs 3 restarts
    res_1 = run_qaoa(qubo, reps=1, seed=42, maxiter=30, restarts=1, backend="ansatz")
    res_3 = run_qaoa(qubo, reps=1, seed=42, maxiter=30, restarts=3, backend="ansatz")

    assert res_3.expected_energy <= res_1.expected_energy + 1e-4


def test_factory_backend_selector():
    b_custom = get_qaoa_backend("custom")
    assert isinstance(b_custom, CustomQAOABackend)

    b_ansatz = get_qaoa_backend("ansatz")
    assert isinstance(b_ansatz, QiskitAnsatzBackend)

    with pytest.raises(ValueError):
        get_qaoa_backend("invalid_backend_name")
