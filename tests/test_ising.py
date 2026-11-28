"""
Tests for Ising Spin Hamiltonian Mapping and Mathematical Equivalence.
CIT – IBM Qiskit Fall Fest 2026
"""

import pytest
import numpy as np
from qiskit.quantum_info import Statevector
from quantumflow.network_model import build_scenario, candidate_paths
from quantumflow.qubo_builder import build_qubo
from quantumflow.ising import (
    to_ising, to_ising_algebraic, to_ising_qiskit_opt, verify_qubo_ising_equivalence
)


def test_ising_dual_conversion_and_mathematical_equivalence():
    """
    Critical Test: Verifies that <x|H_C|x> == E_QUBO(x) within 1e-8
    across all computational basis states for both algebraic and Qiskit Optimization paths.
    """
    sc = build_scenario("normal", seed=0, n_flows=3)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    # 1. Test Qiskit Optimization conversion path
    op_opt, off_opt = to_ising_qiskit_opt(qubo)
    assert verify_qubo_ising_equivalence(qubo, op_opt, off_opt, tolerance=1e-8)

    # 2. Test Direct Algebraic conversion path
    op_alg, off_alg = to_ising_algebraic(qubo)
    assert verify_qubo_ising_equivalence(qubo, op_alg, off_alg, tolerance=1e-8)

    # 3. Verify both operators have identical diagonal spectrum
    diag_opt = np.real(np.diag(op_opt.to_matrix())) + off_opt
    diag_alg = np.real(np.diag(op_alg.to_matrix())) + off_alg
    assert np.allclose(diag_opt, diag_alg, atol=1e-8)


def test_ising_little_endian_consistency():
    """
    Verifies that Qiskit little-endian qubit conventions match QUBO variable indices.
    """
    sc = build_scenario("normal", seed=42, n_flows=2)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)
    op, off = to_ising(qubo)

    n = qubo.num_variables
    # Test specific bit patterns
    for idx in [0, 1, 2, 2**n - 1]:
        label = format(idx, f"0{n}b")
        sv = Statevector.from_label(label)
        ising_val = float(sv.expectation_value(op).real) + off
        qubo_val = qubo.evaluate_bitstring(idx)
        assert abs(ising_val - qubo_val) < 1e-8
