"""
Tests for Centralized Reproducibility and SeedSequence Decoupling.
CIT – IBM Qiskit Fall Fest 2026
"""

import pytest
import numpy as np
from quantumflow.reproducibility import ExperimentReproducibility


def test_reproducibility_identical_seeds():
    """Identical master seeds must produce identical random streams across all subsystems."""
    rep1 = ExperimentReproducibility(master_seed=123)
    rep2 = ExperimentReproducibility(master_seed=123)

    assert rep1.seeds_metadata == rep2.seeds_metadata

    # Check topology stream
    rng_t1 = rep1.get_topology_python_rng()
    rng_t2 = rep2.get_topology_python_rng()
    assert [rng_t1.random() for _ in range(10)] == [rng_t2.random() for _ in range(10)]

    # Check QAOA parameter stream
    rng_q1 = rep1.get_qaoa_param_rng()
    rng_q2 = rep2.get_qaoa_param_rng()
    assert np.allclose(rng_q1.uniform(0, 1, 10), rng_q2.uniform(0, 1, 10))


def test_reproducibility_different_seeds():
    """Different master seeds must produce independent random streams."""
    rep1 = ExperimentReproducibility(master_seed=100)
    rep2 = ExperimentReproducibility(master_seed=200)

    assert rep1.seeds_metadata != rep2.seeds_metadata
    rng_t1 = rep1.get_topology_python_rng()
    rng_t2 = rep2.get_topology_python_rng()
    assert rng_t1.random() != rng_t2.random()


def test_subsystem_independence():
    """Consuming numbers in one subsystem must NOT advance or alter another subsystem."""
    rep_a = ExperimentReproducibility(master_seed=777)
    rep_b = ExperimentReproducibility(master_seed=777)

    # In rep_a, heavily consume traffic RNG
    rng_traffic_a = rep_a.get_traffic_python_rng()
    for _ in range(500):
        _ = rng_traffic_a.random()

    # Now verify QAOA parameter RNGs are completely identical
    rng_qaoa_a = rep_a.get_qaoa_param_rng()
    rng_qaoa_b = rep_b.get_qaoa_param_rng()
    assert np.allclose(rng_qaoa_a.uniform(0, 1, 10), rng_qaoa_b.uniform(0, 1, 10))
