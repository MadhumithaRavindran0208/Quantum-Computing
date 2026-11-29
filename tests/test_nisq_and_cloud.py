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


def test_normal_scenario_qaoa_matches_exact_direct_paths():
    """Verify QAOA (p=3 + linear ramp warm-start) matches Exact QUBO and MILP direct paths."""
    from quantumflow.network_model import build_scenario
    from quantumflow.benchmark import run_instance
    from quantumflow.ising import to_ising

    sc = build_scenario("normal", seed=0, n_flows=4)
    rows, art = run_instance(sc, k=3, reps=3, seed=0, maxiter=100, restarts=2, backend="ansatz", shots=2048)

    op, off = to_ising(art["qubo"])
    ising_diag = np.real(np.diag(op.to_matrix())) + off
    ising_min_idx = int(np.argmin(ising_diag))
    ising_paths, ok, _ = art["qubo"].decode(ising_min_idx)
    assert ok
    assert ising_paths == art["plans"]["MILP"]
    assert ising_paths == art["plans"]["Exact (QUBO brute force)"]
    assert art["plans"]["QAOA"] == art["plans"]["Exact (QUBO brute force)"]


def test_real_backbone_and_json_scenarios():
    """Verify NSFNet backbone, Bottleneck Diamond, and data/scenarios.json presets differentiate solvers."""
    from quantumflow.network_model import build_scenario, load_json_scenario
    from quantumflow.benchmark import run_instance

    # 1. JSON scenario_surge on Bottleneck Diamond: Dijkstra overloads core while QAOA stays feasible
    sc_dia = load_json_scenario("scenario_surge")
    rows_dia, art_dia = run_instance(sc_dia, k=3, reps=3, seed=0, maxiter=60, restarts=2)
    by_solver = {r["solver"]: r for r in rows_dia}
    assert by_solver["Dijkstra"]["feasible"] is False
    assert by_solver["QAOA"]["feasible"] is True
    assert by_solver["QAOA"]["total_cost"] < by_solver["Dijkstra"]["total_cost"]

    # 2. NSFNet 14-node US backbone topology
    sc_nsf = build_scenario("failure", seed=0, n_flows=3, topology_name="nsfnet")
    assert len(sc_nsf["G"].nodes) == 14
    assert len(sc_nsf["failed"]) == 1


def test_congestion_mesh_6_and_png_export(tmp_path):
    """Verify integrated 6-node congestion mesh, static PNG export, and standalone demo."""
    from quantumflow.network_model import NetworkTopology, build_scenario
    from quantumflow.visualizer import export_topology_png
    from examples.six_node_routing_demo import run_six_node_demo

    topo6 = NetworkTopology.create_congestion_mesh_6()
    assert len(topo6.nodes) == 6
    assert len(topo6.links) == 10
    G = topo6.to_networkx()
    # Edge A-C (0-2) has base latency 5.0 * (1 + 0.35) = 6.75
    assert abs(G.edges[0, 2]["weight"] - 6.75) < 1e-6

    sc6 = build_scenario("normal", seed=0, n_flows=3, topology_name="congestion_6")
    assert len(sc6["flows"]) == 3

    png_file = str(tmp_path / "topo6.png")
    saved = export_topology_png(topo6, out_path=png_file)
    if saved is not None:
        import os
        assert os.path.exists(saved)

    demo_out = run_six_node_demo(shots=512, depth=2)
    assert demo_out["route"] is not None
    assert abs(demo_out["route"].cost - demo_out["classical"].cost) < 1e-6


def test_dual_stage_execution_manager_generic_backend(tmp_path):
    """Verify Train-on-Simulator -> Sample-on-Hardware pipeline and comparative metrics."""
    from qiskit.providers.fake_provider import GenericBackendV2
    from quantumflow.network import build_scenario, candidate_paths
    from quantumflow.qubo_builder import build_qubo
    from quantumflow.hardware_interface import QuantumExecutionManager, ExecutionMode, DualStageResult

    sc = build_scenario("normal", seed=0, n_flows=2)
    cands = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], cands)

    mock_qpu = GenericBackendV2(num_qubits=len(qubo.Q), basis_gates=["rz", "rx", "sx", "x", "cx"], seed=0)
    params_file = tmp_path / "trained_qaoa.json"

    mgr = QuantumExecutionManager(
        mode=ExecutionMode.DUAL_STAGE,
        training_backend=ExecutionMode.STATEVECTOR,
        execution_backend=mock_qpu,
    )
    dual = mgr.run_dual_stage(
        qubo,
        scenario=sc,
        reps=2,
        seed=0,
        maxiter=30,
        restarts=1,
        shots=512,
        save_params_path=str(params_file),
    )

    assert isinstance(dual, DualStageResult)
    assert params_file.exists()
    assert dual.sim_result["nfev"] > 0
    assert dual.hw_result["nfev"] == 0
    assert len(dual.sim_probabilities) == 2 ** len(qubo.Q)
    assert len(dual.hw_probabilities) == 2 ** len(qubo.Q)

    comp = dual.comparison_metrics
    for key in [
        "sim_expectation", "hw_expectation", "sim_hw_energy_gap",
        "distribution_fidelity", "bitstring_overlap",
        "sim_valid_sample_frac", "hw_valid_sample_frac",
        "sim_feasible", "hw_feasible", "sim_cost", "hw_cost",
        "sim_hop_count", "hw_hop_count",
    ]:
        assert key in comp
    assert 0.0 <= comp["distribution_fidelity"] <= 1.000001
    assert 0.0 <= comp["bitstring_overlap"] <= 1.000001

    rows = dual.to_side_by_side_rows(scenario_name=sc["name"], seed=0)
    assert len(rows) == 2
    assert rows[0]["stage"] == "simulator_training"
    assert rows[1]["stage"] == "hardware_execution"
    assert rows[1]["nfev"] == 0


def test_dual_stage_qbraid_parameter_transfer():
    """Verify qBraid submission accepts optimal_theta directly without invoking optimizer."""
    from qiskit.primitives import StatevectorSampler
    from quantumflow.network import build_scenario, candidate_paths
    from quantumflow.qubo_builder import build_qubo
    from quantumflow.qaoa import train_qaoa_parameters, run_qaoa_qbraid
    from quantumflow.evaluator import compare_simulator_vs_hardware

    class _MockResult:
        def __init__(self, counts):
            self.data = type("_D", (), {"get_counts": lambda s: counts})()

    class _MockJob:
        id = "mock-qb-dual-1"
        def __init__(self, qc, shots):
            pub = StatevectorSampler().run([qc], shots=shots).result()[0]
            self._counts = pub.data.meas.get_counts()
        def result(self):
            return _MockResult(self._counts)

    class _MockDevice:
        id = "mock:qbraid:qir"
        profile = {"max_shots": 1000}
        def run(self, qc, shots=500):
            return _MockJob(qc, shots)

    sc = build_scenario("normal", seed=0, n_flows=2)
    cands = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], cands)

    sim_res = train_qaoa_parameters(qubo, reps=2, seed=0, maxiter=25, restarts=1, shots=512)
    assert sim_res["nfev"] > 0

    qb_res = run_qaoa_qbraid(
        qubo,
        reps=2,
        seed=0,
        shots=512,
        device=_MockDevice(),
        optimal_theta=sim_res["optimal_theta"],
    )
    assert qb_res["nfev"] == 0
    assert qb_res["job_id"] == "mock-qb-dual-1"

    comp = compare_simulator_vs_hardware(sim_res, qb_res, scenario=sc, lnorm=qubo.lnorm)
    assert comp["distribution_fidelity"] > 0.85


def test_dual_stage_scenarios_json_schema():
    """Verify benchmark runner emits simulator_output and hardware_output for every scenarios.json case."""
    import os
    from quantumflow.benchmark import run_dual_stage_scenarios_json

    json_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "scenarios.json"))
    solver_rows, pair_rows = run_dual_stage_scenarios_json(
        json_path=json_path,
        k=2,
        reps=1,
        seeds=[0],
        maxiter=15,
        restarts=1,
        shots=256,
    )
    assert len(pair_rows) == 3
    ids = {r["scenario_id"] for r in pair_rows}
    assert ids == {"scenario_normal", "scenario_surge", "scenario_nsfnet"}

    for pr in pair_rows:
        for col in [
            "simulator_output_cost", "simulator_output_avg_latency", "simulator_output_hop_count",
            "simulator_output_feasible", "simulator_output_time_s",
            "hardware_output_cost", "hardware_output_avg_latency", "hardware_output_hop_count",
            "hardware_output_feasible", "hardware_output_time_s",
            "sim_hw_energy_gap", "distribution_fidelity",
        ]:
            assert col in pr

    hw_rows = [r for r in solver_rows if r["solver"] == "QAOA (Hardware)"]
    sim_rows = [r for r in solver_rows if r["solver"] == "QAOA"]
    assert len(hw_rows) == 3
    assert len(sim_rows) == 3




