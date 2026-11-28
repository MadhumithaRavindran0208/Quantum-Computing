"""
Tests for Statevector Simulation and Finite-Shot Measurement Engine.
CIT – IBM Qiskit Fall Fest 2026
"""

import pytest
import numpy as np
from quantumflow.network_model import build_scenario, candidate_paths
from quantumflow.qubo_builder import build_qubo
from quantumflow.simulation import sample_measurement_shots


def test_sample_measurement_shots_preserves_shot_multiplicity():
    """
    CRITICAL TEST: Verifies that repeated shot outcomes are preserved
    when evaluating the valid-shot fraction (no premature np.unique()).
    """
    sc = build_scenario("normal", seed=0, n_flows=2)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    # Create uniform probabilities
    n = qubo.num_variables
    probs = np.full(2 ** n, 1.0 / (2 ** n))

    shots = 1000
    res = sample_measurement_shots(qubo, probs, shots=shots, rng=np.random.default_rng(42))

    assert res.total_shots == shots
    assert res.valid_shots_count + res.invalid_shots_count == shots
    assert abs(res.valid_sample_frac - (res.valid_shots_count / shots)) < 1e-9
    assert sum(res.empirical_counts.values()) == shots


def test_sample_measurement_shots_deterministic_seed():
    sc = build_scenario("normal", seed=0, n_flows=2)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    probs = np.full(2 ** qubo.num_variables, 1.0 / (2 ** qubo.num_variables))
    res1 = sample_measurement_shots(qubo, probs, shots=500, rng=np.random.default_rng(99))
    res2 = sample_measurement_shots(qubo, probs, shots=500, rng=np.random.default_rng(99))

    assert res1.chosen_int == res2.chosen_int
    assert res1.valid_shots_count == res2.valid_shots_count
    assert res1.empirical_counts == res2.empirical_counts
