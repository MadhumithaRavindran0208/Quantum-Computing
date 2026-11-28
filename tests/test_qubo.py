"""
Tests for Unified QUBO Formulation, Upper-Triangular Matrix, and Constraints.
CIT – IBM Qiskit Fall Fest 2026
"""

import pytest
import numpy as np
from quantumflow.network_model import build_scenario, candidate_paths
from quantumflow.qubo_builder import build_qubo, DEFAULT_LAM1, DEFAULT_LAM2, DEFAULT_MU


def test_qubo_matrix_upper_triangular():
    """Verify QUBO matrix Q is strictly upper-triangular."""
    sc = build_scenario("normal", seed=0, n_flows=3)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    n = qubo.num_variables
    for i in range(n):
        for j in range(i):
            assert qubo.Q[i, j] == 0.0, f"Q[{i},{j}] is non-zero in lower triangle!"


def test_qubo_direct_energy_evaluation():
    """Verify that evaluate_bitstring matches x @ Q @ x + const."""
    sc = build_scenario("normal", seed=0, n_flows=2)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    n = qubo.num_variables
    for idx in range(2 ** n):
        bitstring = format(idx, f"0{n}b")
        x = np.array([(idx >> i) & 1 for i in range(n)], dtype=float)
        direct_calc = float(x @ qubo.Q @ x + qubo.const)
        eval_calc = qubo.evaluate_bitstring(idx)
        assert abs(direct_calc - eval_calc) < 1e-10


def test_exactly_one_path_constraint_penalty():
    """Verify that violating the one-hot constraint incurs heavy lambda_1 penalty."""
    sc = build_scenario("normal", seed=0, n_flows=2)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps, lam1=100.0, lam2=0.0, mu=0.0)

    # Valid one-hot: flow 0 takes path 0 (var 0=1, var 1=0), flow 1 takes path 0 (var 2=1, var 3=0)
    # Bit pattern: var 0=1, var 1=0, var 2=1, var 3=0 -> bit integer = 1 + 4 = 5
    e_valid = qubo.evaluate_bitstring(5)
    _, is_valid, _ = qubo.decode(5)
    assert is_valid is True

    # Invalid: flow 0 takes 0 paths, flow 1 takes path 0 (bit integer = 4)
    e_zero_paths = qubo.evaluate_bitstring(4)
    _, is_valid_zero, _ = qubo.decode(4)
    assert is_valid_zero is False
    assert e_zero_paths >= e_valid + 50.0

    # Invalid: flow 0 takes 2 paths (var 0=1, var 1=1), flow 1 takes path 0 (bit integer = 7)
    e_two_paths = qubo.evaluate_bitstring(7)
    _, is_valid_two, _ = qubo.decode(7)
    assert is_valid_two is False
    assert e_two_paths >= e_valid + 50.0
