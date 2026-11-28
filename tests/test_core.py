import numpy as np, pytest
from quantumflow.network import build_scenario, candidate_paths, path_edges
from quantumflow.qubo import build_qubo, energies, decode, MAX_QUBITS
from quantumflow.qaoa import to_ising, run_qaoa, run_qaoa_ibm, run_qaoa_qbraid
from quantumflow.baselines import dijkstra, greedy, milp_solver
from quantumflow.metrics import evaluate

def setup(scen="normal", seed=0, nf=3, k=3):
    sc = build_scenario(scen, seed, nf); ps = candidate_paths(sc["G"], sc["flows"], k)
    return sc, ps, build_qubo(sc["G"], sc["flows"], ps)

def test_ising_matches_qubo():
    _, _, q = setup()
    op, off = to_ising(q)
    assert np.allclose(np.real(np.diag(op.to_matrix())) + off, energies(q))

def test_ground_state_is_valid_onehot():
    _, _, q = setup()
    assert decode(q, int(np.argmin(energies(q))))[1]

def test_failure_scenarios_stay_connected_and_remove_links():
    for s, n in [("failure", 1), ("multi_failure", 2)]:
        sc = build_scenario(s, 1, 4)
        assert len(sc["failed"]) == n and all(not sc["G"].has_edge(*e) for e in sc["failed"])
        for p in dijkstra(sc["G"], sc["flows"]):
            assert all(sc["G"].has_edge(*e) for e in path_edges(p))

def test_baselines_return_valid_paths():
    sc, ps, q = setup()
    for plan in (dijkstra(sc["G"], sc["flows"]), greedy(sc["G"], sc["flows"]),
                 milp_solver(sc["G"], sc["flows"], ps, q.lnorm)):
        for (s, t, _), p in zip(sc["flows"], plan):
            assert p[0] == s and p[-1] == t
        assert evaluate(sc["G"], sc["flows"], plan, q.lnorm)["max_util"] > 0

def test_qaoa_beats_uniform_superposition():
    _, _, q = setup(nf=3)
    r = run_qaoa(q, reps=2, seed=0, maxiter=60, restarts=2)
    assert r["expectation"] < energies(q).mean()          # optimiser learned something
    assert r["probs"].sum() == pytest.approx(1.0)

def test_qubit_cap_enforced():
    sc = build_scenario("normal", 0, 7)
    with pytest.raises(ValueError):
        build_qubo(sc["G"], sc["flows"], candidate_paths(sc["G"], sc["flows"], 3))

def test_qaoa_ibm_with_mock_backend():
    from qiskit.providers.fake_provider import GenericBackendV2
    _, _, q = setup(nf=2, k=2)
    backend = GenericBackendV2(num_qubits=len(q.Q), seed=0)
    r = run_qaoa_ibm(q, reps=1, seed=0, maxiter=20, restarts=1, shots=256, backend=backend)
    assert r["job_id"]
    assert r["probs"].sum() == pytest.approx(1.0)
    assert r["paths"] is not None

def test_qaoa_qbraid_with_mock_device():
    from qiskit.primitives import StatevectorSampler
    _, _, q = setup(nf=2, k=2)

    class MockJob:
        id = "qbraid-mock-job-1"
        def __init__(self, counts):
            self._counts = counts
        def result(self):
            counts = self._counts
            return type("Res", (), {"data": type("Data", (), {"get_counts": staticmethod(lambda: counts)})()})()

    class MockDevice:
        id = "qbraid:mock:device"
        def run(self, qc, shots=256):
            res = StatevectorSampler().run([qc], shots=shots).result()[0]
            return MockJob(res.join_data().get_counts())

    r = run_qaoa_qbraid(q, reps=1, seed=0, maxiter=20, restarts=1, shots=256, device=MockDevice())
    assert r["job_id"] == "qbraid-mock-job-1"
    assert r["probs"].sum() == pytest.approx(1.0)
    assert r["paths"] is not None
