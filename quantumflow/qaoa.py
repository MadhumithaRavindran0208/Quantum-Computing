"""Stages 3-4: QAOA (Qiskit) + SciPy COBYLA, sampling and decoding.
Simulation is exact statevector (no hardware, no shot noise in the optimisation loop);
the QUBO is diagonal, so <H> = sum_x |amp(x)|^2 * E(x).
Also supports sampling the optimised circuit on real IBM Quantum hardware via SamplerV2."""
import os
import time
import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_optimization import QuadraticProgram
from .qubo import energies, decode

def to_ising(q):
    """QUBO -> (SparsePauliOp cost Hamiltonian, offset) via qiskit-optimization."""
    n = len(q.Q)
    qp = QuadraticProgram()
    qp.binary_var_list(n)
    qp.minimize(constant=q.const,
                linear={i: q.Q[i, i] for i in range(n)},
                quadratic={(i, j): q.Q[i, j] for i in range(n) for j in range(i + 1, n) if q.Q[i, j]})
    return qp.to_ising()

def _decode_samples(q, E, p, samples):
    """Pick lowest-energy valid bitstring from unique sample indices."""
    valid = [s for s in samples if decode(q, int(s))[1]]
    chosen = min(valid, key=lambda s: E[s]) if valid else None
    return dict(
        chosen=None if chosen is None else int(chosen),
        paths=None if chosen is None else decode(q, int(chosen))[0],
        valid_sample_frac=len(valid) / len(samples) if len(samples) else 0.0,
        p_ground=float(p[np.isclose(E, E.min())].sum()),
    )

def run_qaoa(q, reps=2, seed=0, maxiter=150, restarts=3, shots=2048):
    t0 = time.perf_counter()
    n, E = len(q.Q), energies(q)
    op, _ = to_ising(q)
    ansatz = transpile(QAOAAnsatz(op, reps=reps), basis_gates=["rz", "rx", "h", "cx"], optimization_level=0)
    rng, hist, best, nfev = np.random.default_rng(seed), [], None, 0

    def probs(theta):
        return Statevector(ansatz.assign_parameters(theta)).probabilities()

    for _ in range(restarts):
        trace = []
        def f(theta):
            v = float(probs(theta) @ E); trace.append(v); return v
        r = minimize(f, rng.uniform(0, np.pi, ansatz.num_parameters), method="COBYLA",
                     options={"maxiter": maxiter})
        nfev += r.nfev
        if best is None or r.fun < best.fun:
            best, hist = r, trace
    p = probs(best.x)
    t_opt = time.perf_counter() - t0

    # Stage 4: sample, keep lowest-energy sample that selects exactly one path per flow.
    samples = np.unique(rng.choice(2 ** n, size=shots, p=p / p.sum()))
    dec = _decode_samples(q, E, p, samples)
    return dict(probs=p, E=E, expectation=float(best.fun), theta=best.x, history=hist, nfev=nfev,
                n_qubits=n, depth=ansatz.depth(), reps=reps, time_s=t_opt, **dec)

def run_qaoa_ibm(q, reps=2, seed=0, maxiter=150, restarts=3, shots=2048,
                 token=None, channel=None, instance=None, backend_name=None,
                 sim_result=None, backend=None):
    """Optimise QAOA angles locally, then sample the circuit on IBM Quantum hardware (SamplerV2)."""
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    sim = sim_result if sim_result is not None else run_qaoa(
        q, reps=reps, seed=seed, maxiter=maxiter, restarts=restarts, shots=shots
    )
    n, E = len(q.Q), sim["E"]
    op, _ = to_ising(q)

    t0 = time.perf_counter()
    if backend is None:
        tok = token or os.environ.get("IBM_QUANTUM_TOKEN") or None
        svc_kw = {k: v for k, v in [("channel", channel), ("token", tok), ("instance", instance)] if v}
        service = QiskitRuntimeService(**svc_kw)
        backend = (service.backend(backend_name) if backend_name
                   else service.least_busy(operational=True, simulator=False, min_num_qubits=n))

    qc = QAOAAnsatz(op, reps=reps).assign_parameters(sim["theta"])
    qc.measure_all()
    isa_qc = generate_preset_pass_manager(backend=backend, optimization_level=3).run(qc)

    sampler = SamplerV2(mode=backend)
    job = sampler.run([isa_qc], shots=shots)
    counts = job.result()[0].join_data().get_counts()
    t_qpu = time.perf_counter() - t0

    p = np.zeros(2 ** n, dtype=float)
    for bitstr, cnt in counts.items():
        p[int(bitstr.replace(" ", ""), 2)] += cnt
    total = p.sum()
    if total > 0:
        p /= total

    samples = [int(bitstr.replace(" ", ""), 2) for bitstr in counts]
    dec = _decode_samples(q, E, p, samples)
    return dict(probs=p, E=E, expectation=float(p @ E), theta=sim["theta"], history=sim["history"],
                nfev=sim["nfev"], n_qubits=n, depth=isa_qc.depth(), reps=reps, time_s=t_qpu,
                backend_name=backend.name, job_id=job.job_id(), counts=counts, **dec)

def run_qaoa_qbraid(q, reps=2, seed=0, maxiter=150, restarts=3, shots=1000,
                    api_key=None, device_id="qbraid:qbraid:sim:qir-sv",
                    sim_result=None, device=None):
    """Optimise QAOA angles locally, then sample the circuit on a qBraid device (QPU or cloud simulator)."""
    sim = sim_result if sim_result is not None else run_qaoa(
        q, reps=reps, seed=seed, maxiter=maxiter, restarts=restarts, shots=shots
    )
    n, E = len(q.Q), sim["E"]
    op, _ = to_ising(q)

    t0 = time.perf_counter()
    if device is None:
        from qbraid.runtime import QbraidProvider
        key = api_key or os.environ.get("QBRAID_API_KEY") or None
        provider = QbraidProvider(api_key=key) if key else QbraidProvider()
        device = provider.get_device(device_id)

    max_shots = getattr(getattr(device, "profile", None), "max_shots", None)
    if max_shots is None and isinstance(getattr(device, "profile", None), dict):
        max_shots = device.profile.get("max_shots")
    if max_shots:
        shots = min(shots, int(max_shots))

    qc = transpile(
        QAOAAnsatz(op, reps=reps).assign_parameters(sim["theta"]),
        basis_gates=["rz", "rx", "h", "cx"],
        optimization_level=1,
    )
    qc.measure_all()

    job = device.run(qc, shots=shots)
    counts = job.result().data.get_counts()
    t_qpu = time.perf_counter() - t0

    p = np.zeros(2 ** n, dtype=float)
    for bitstr, cnt in counts.items():
        p[int(bitstr.replace(" ", ""), 2)] += cnt
    total = p.sum()
    if total > 0:
        p /= total

    samples = [int(bitstr.replace(" ", ""), 2) for bitstr in counts]
    dec = _decode_samples(q, E, p, samples)
    return dict(probs=p, E=E, expectation=float(p @ E), theta=sim["theta"], history=sim["history"],
                nfev=sim["nfev"], n_qubits=n, depth=qc.depth(), reps=reps, time_s=t_qpu,
                device_id=getattr(device, "id", device_id), job_id=job.id, counts=counts, **dec)
