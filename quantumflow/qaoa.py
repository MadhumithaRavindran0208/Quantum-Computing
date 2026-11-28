"""Stages 3-4: QAOA (Qiskit) + SciPy COBYLA, sampling and decoding.
Simulation is exact statevector (no hardware, no shot noise in the optimisation loop);
the QUBO is diagonal, so <H> = sum_x |amp(x)|^2 * E(x)."""
import time
import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import Statevector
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
    valid = [s for s in samples if decode(q, int(s))[1]]
    chosen = min(valid, key=lambda s: E[s]) if valid else None
    return dict(probs=p, E=E, expectation=float(best.fun), theta=best.x, history=hist, nfev=nfev,
                n_qubits=n, depth=ansatz.depth(), reps=reps, time_s=t_opt,
                chosen=None if chosen is None else int(chosen),
                paths=None if chosen is None else decode(q, int(chosen))[0],
                valid_sample_frac=len(valid) / len(samples),
                p_ground=float(p[np.isclose(E, E.min())].sum()))
