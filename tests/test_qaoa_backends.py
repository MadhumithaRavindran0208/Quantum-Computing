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


def test_pretrained_parameter_transfer_bypasses_optimizer(tmp_path):
    """Verify both backends accept trained angles without re-invoking optimizer (nfev == 0)."""
    from quantumflow.network_model import build_scenario, candidate_paths
    from quantumflow.qubo_builder import build_qubo
    from quantumflow.qaoa_backends import build_bound_circuit

    sc = build_scenario("normal", seed=0, n_flows=2)
    cands = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], cands)

    for b_name in ("custom", "ansatz"):
        backend = get_qaoa_backend(b_name)
        trained = backend.solve(qubo, reps=2, seed=0, maxiter=30, restarts=1, shots=256)
        assert trained.nfev > 0

        params_path = tmp_path / f"{b_name}_params.json"
        exported = trained.export_parameters(filepath=str(params_path))
        assert params_path.exists()
        assert len(exported["optimal_theta"]) == 4
        assert trained.export_bound_circuit_qasm()

        bound_qc = build_bound_circuit(
            qubo, reps=2, backend=b_name, optimal_theta=exported["optimal_theta"], measure=True
        )
        assert len(bound_qc.parameters) == 0
        assert bound_qc.num_clbits == qubo.qubo_matrix.shape[0] if hasattr(qubo, "qubo_matrix") else bound_qc.num_clbits > 0

        inf_theta = backend.solve(
            qubo, reps=2, seed=0, shots=256, optimal_theta=exported["optimal_theta"]
        )
        inf_split = backend.solve(
            qubo,
            reps=2,
            seed=0,
            shots=256,
            optimal_gamma=exported["optimal_gamma"],
            optimal_beta=exported["optimal_beta"],
        )
        assert inf_theta.nfev == 0
        assert inf_split.nfev == 0
        assert abs(inf_theta.expected_energy - trained.expected_energy) < 1e-6
        assert abs(inf_split.expected_energy - trained.expected_energy) < 1e-6


def test_qaoa_solver_and_facade_decoupled_execution():
    """Verify QAOASolver and facade run_qaoa support inference-only bound parameter transfer."""
    from quantumflow.network_model import build_scenario, candidate_paths
    from quantumflow.qubo_builder import build_qubo
    from quantumflow.qaoa_solver import QAOASolver
    from quantumflow.qaoa import train_qaoa_parameters, run_qaoa, build_bound_circuit

    sc = build_scenario("normal", seed=1, n_flows=2)
    cands = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], cands)

    solver = QAOASolver(reps=2, max_iter=25, random_seed=1)
    res_train = solver.solve(qubo, shots=256)
    exported = QAOASolver.export_parameters(res_train)
    bound_qc = solver.build_bound_circuit(qubo, res_train, measure=True)
    assert len(bound_qc.parameters) == 0

    res_infer = solver.solve(qubo, optimal_theta=exported["optimal_theta"], shots=256)
    assert res_infer.nfev == 0
    assert abs(res_infer.expected_energy - res_train.expected_energy) < 1e-6

    sim_res = train_qaoa_parameters(qubo, reps=2, seed=1, maxiter=25, restarts=1, shots=256)
    inf_res = run_qaoa(qubo, reps=2, seed=1, shots=256, optimal_theta=sim_res["optimal_theta"])
    facade_qc = build_bound_circuit(qubo, reps=2, optimal_theta=sim_res["optimal_theta"], measure=True)
    assert inf_res["nfev"] == 0
    assert abs(inf_res["expectation"] - sim_res["expectation"]) < 1e-6
    assert len(facade_qc.parameters) == 0
