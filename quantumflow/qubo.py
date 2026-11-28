"""Stage 2: QUBO construction. One binary variable x[f,p] per (flow, candidate path).

E(x) = sum w x                      routing cost (path latency / max latency)
     + mu   * sum_e (U_e / C_e)^2   quadratic congestion (exact in binary x)
     + lam2 * #(pairs sharing link e with d_a+d_b > C_e)   capacity penalty (pairwise)
     + lam1 * sum_f (sum_p x[f,p] - 1)^2                   one path per flow
Deviation from proposal: max(0, U_e - C_e)^2 is not quadratic in binary x (needs slack
bits); we use the quadratic load term + pairwise overload penalty, and Stage 4 validates
true capacity feasibility. See README, "Design decisions"."""
from dataclasses import dataclass
import numpy as np
from .network import path_edges

LAM1, LAM2, MU = 3.0, 3.0, 0.5
MAX_QUBITS = 20

@dataclass
class Qubo:
    Q: np.ndarray      # upper-triangular; diagonal = linear terms
    const: float
    vars: list         # [(flow_idx, path_idx)]
    paths: list        # candidate paths per flow
    lnorm: float       # latency normaliser

    @property
    def num_variables(self) -> int:
        return len(self.Q)

    def evaluate_bitstring(self, bitstring) -> float:
        n = len(self.Q)
        if isinstance(bitstring, str):
            x = np.array([int(b) for b in bitstring], dtype=float)
        elif isinstance(bitstring, (int, np.integer)):
            x = np.array([(int(bitstring) >> i) & 1 for i in range(n)], dtype=float)
        else:
            x = np.asarray(bitstring, dtype=float)
        return float(x @ self.Q @ x + self.const)

    def compute_all_energies(self) -> np.ndarray:
        return energies(self)

def path_lat(G, p):
    return sum(G.edges[e]["lat"] for e in path_edges(p))

def build_qubo(G, flows, paths, lam1=LAM1, lam2=LAM2, mu=MU):
    vs = [(f, p) for f, ps in enumerate(paths) for p in range(len(ps))]
    n = len(vs)
    if n > MAX_QUBITS:
        raise ValueError(f"{n} qubits > MAX_QUBITS={MAX_QUBITS} (statevector limit)")
    lnorm = max(path_lat(G, q) for ps in paths for q in ps)
    use = [set(path_edges(paths[f][p])) for f, p in vs]
    d = [flows[f][2] for f, _ in vs]
    Q = np.zeros((n, n))
    for i, (f, p) in enumerate(vs):
        Q[i, i] += path_lat(G, paths[f][p]) / lnorm - lam1
        for e in use[i]:
            c = G.edges[e]["cap"]
            Q[i, i] += mu * d[i] ** 2 / c ** 2 + (lam2 if d[i] > c else 0)
        for j in range(i + 1, n):
            if vs[j][0] == f:
                Q[i, j] += 2 * lam1
                continue
            for e in use[i] & use[j]:
                c = G.edges[e]["cap"]
                Q[i, j] += 2 * mu * d[i] * d[j] / c ** 2 + (lam2 if d[i] + d[j] > c else 0)
    return Qubo(Q, lam1 * len(flows), vs, paths, lnorm)

def energies(q):
    """Energy of every one of the 2^n bitstrings (qubit i = bit i of the index)."""
    n = len(q.Q)
    B = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
    return ((B @ q.Q) * B).sum(1) + q.const

def decode(q, idx):
    """Bitstring index -> (paths per flow or None, valid). Valid = exactly one path per flow."""
    pick = {}
    for i, (f, p) in enumerate(q.vars):
        if (idx >> i) & 1:
            pick.setdefault(f, []).append(p)
    ok = len(pick) == len(q.paths) and all(len(v) == 1 for v in pick.values())
    return ([q.paths[f][pick[f][0]] for f in range(len(q.paths))] if ok else None), ok
