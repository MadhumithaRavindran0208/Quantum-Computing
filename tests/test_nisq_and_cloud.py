"""
Tests for NISQ Noise Emulation, Approximation Ratio, Telemetry Link Weights, and Cloud Modules.
CIT – IBM Qiskit Fall Fest 2026
"""

import numpy as np
from quantumflow.network_model import NetworkTopology, Link
from quantumflow.qubo_builder import build_qubo
from quantumflow.candidate_paths import candidate_paths
from quantumflow.simulation import sample_measurement_shots
from quantumflow.qaoa import run_qaoa, run_qaoa_ibm, run_qaoa_qbraid


def test_nisq_depolarizing_noise_reduces_concentration():
    """Verify depolarizing noise channel moves distribution toward uniform noise."""
    topo = NetworkTopology.create_8node_mesh()
    G = topo.to_networkx()
    flows = [(0, 4, 3.0), (1, 5, 3.0)]
    paths = candidate_paths(G, flows, k=2)
    qubo = build_qubo(G, flows, paths)

    # Pure ground state distribution (spike at state 0)
    probs = np.zeros(2 ** qubo.num_variables)
    probs[0] = 1.0

    rng1 = np.random.default_rng(123)
    res_ideal = sample_measurement_shots(qubo, probs, shots=500, rng=rng1, noise_rate=0.0)
    assert res_ideal.noise_rate == 0.0
    assert len(res_ideal.empirical_counts) == 1

    rng2 = np.random.default_rng(123)
    res_noisy = sample_measurement_shots(qubo, probs, shots=500, rng=rng2, noise_rate=0.5)
    assert res_noisy.noise_rate == 0.5
    assert len(res_noisy.empirical_counts) > 1
    assert 0.0 <= res_noisy.approx_ratio <= 1.0


def test_qaoa_noise_rate_and_approximation_ratio():
    """Verify run_qaoa computes approx_ratio and supports noise_rate."""
    topo = NetworkTopology.create_8node_mesh()
    G = topo.to_networkx()
    flows = [(0, 4, 3.0), (2, 6, 3.0)]
    paths = candidate_paths(G, flows, k=2)
    qubo = build_qubo(G, flows, paths)

    res = run_qaoa(qubo, reps=1, seed=42, maxiter=20, restarts=1, shots=256, noise_rate=0.05)
    assert "approx_ratio" in res
    assert "noise_rate" in res
    assert res["noise_rate"] == 0.05
    assert 0.0 <= res["approx_ratio"] <= 1.0


def test_telemetry_link_weights():
    """Verify telemetry quality factors adjust effective link latency."""
    link = Link(u=0, v=1, capacity=10.0, latency=4.0, telemetry_weight=1.5, telemetry_jitter=0.5)
    assert link.effective_latency == 4.0 * 1.5 + 0.5


def test_cloud_runner_functions_importable():
    """Verify IBM Runtime and qBraid runner APIs are cleanly exposed."""
    assert callable(run_qaoa_ibm)
    assert callable(run_qaoa_qbraid)


def test_qaoa_result_to_dict_and_benchmark_integration():
    """Verify QAOAResult.to_dict(), optimal_theta, and run_instance -> run_qaoa_ibm interoperability."""
    from qiskit.providers.fake_provider import GenericBackendV2
    from quantumflow.network_model import build_scenario
    from quantumflow.benchmark import run_instance

    sc = build_scenario("normal", seed=0, n_flows=2)
    rows, art = run_instance(sc, k=2, reps=1, seed=0, maxiter=15, restarts=1, backend="ansatz", shots=128)

    d = art["qaoa"].to_dict()
    assert d["n_qubits"] == 4
    assert art["qaoa"].optimal_theta is not None
    assert "qaoa_dict" in art

    # Verify QAOAResult can be forwarded directly to run_qaoa_ibm without rebuilding
    backend = GenericBackendV2(num_qubits=art["qubo"].num_variables, seed=0)
    ibm = run_qaoa_ibm(art["qubo"], reps=1, seed=0, shots=128, sim_result=art["qaoa"], backend=backend)
    assert ibm["nfev"] == art["qaoa"].nfev
    assert ibm["paths"] is not None

