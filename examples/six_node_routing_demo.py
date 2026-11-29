"""
Six-Node Weighted Congestion Routing Prototype (A -> F).
Adapted from quantum_network_routing_github_bundle for QuantumFlow.

Runs a 4-qubit single-source/single-destination QAOA demo on the 6-node
congestion-weighted topology using AerSimulator when available or Qiskit's
built-in StatevectorSampler fallback, with optional IBM Quantum Runtime SamplerV2.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from quantumflow.network_model import NetworkTopology
from quantumflow.visualizer import export_topology_png

SEED = 17
SHOTS = 2048
DEPTH = 2


@dataclass(frozen=True)
class Route:
    nodes: tuple[int, ...]
    cost: float


def build_six_node_network() -> tuple[NetworkTopology, nx.Graph]:
    topo = NetworkTopology.create_congestion_mesh_6()
    return topo, topo.to_networkx(active_only=True)


def route_cost(graph: nx.Graph, path: list[int] | tuple[int, ...]) -> float:
    return sum(float(graph[u][v]["weight"]) for u, v in zip(path, path[1:]))


def dijkstra_baseline(graph: nx.Graph, source: int = 0, target: int = 5) -> Route:
    path = nx.shortest_path(graph, source, target, weight="weight")
    return Route(tuple(path), route_cost(graph, path))


def enumerate_candidate_routes(
    graph: nx.Graph, source: int = 0, target: int = 5, limit: int = 4
) -> list[Route]:
    paths = nx.shortest_simple_paths(graph, source, target, weight="weight")
    routes = [Route(tuple(p), route_cost(graph, p)) for _, p in zip(range(limit), paths)]
    if not routes:
        raise RuntimeError("No route exists between source and target.")
    return routes


def build_one_hot_qubo(routes: list[Route]) -> tuple[np.ndarray, float]:
    n = len(routes)
    max_cost = max(r.cost for r in routes)
    penalty = max_cost + 1.0
    q = np.zeros((n, n), dtype=float)
    for i, route in enumerate(routes):
        q[i, i] = route.cost - penalty
    for i in range(n):
        for j in range(i + 1, n):
            q[i, j] = 2.0 * penalty
    return q, penalty


def qubo_energy(bitstring: str, q: np.ndarray) -> float:
    x = np.array([int(bit) for bit in bitstring[::-1]], dtype=float)
    return float(
        sum(q[i, i] * x[i] for i in range(len(x)))
        + sum(q[i, j] * x[i] * x[j] for i in range(len(x)) for j in range(i + 1, len(x)))
    )


def qaoa_circuit(q: np.ndarray, gammas: np.ndarray, betas: np.ndarray) -> QuantumCircuit:
    n = q.shape[0]
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(gammas, betas):
        for i in range(n):
            linear_z = q[i, i] + sum(q[min(i, j), max(i, j)] / 2 for j in range(n) if j != i)
            qc.rz(-gamma * linear_z, i)
        for i in range(n):
            for j in range(i + 1, n):
                if q[i, j] != 0:
                    qc.rzz(gamma * q[i, j] / 2, i, j)
        for i in range(n):
            qc.rx(2 * beta, i)
    qc.measure_all()
    return qc


def sample_circuit_counts(circuit: QuantumCircuit, shots: int, seed: int) -> dict[str, int]:
    """Sample counts using AerSimulator if installed, falling back to StatevectorSampler."""
    try:
        from qiskit_aer import AerSimulator
        backend = AerSimulator()
        compiled = transpile(circuit, backend, seed_transpiler=seed)
        return backend.run(compiled, shots=shots, seed_simulator=seed).result().get_counts()
    except ImportError:
        from qiskit.primitives import StatevectorSampler
        sampler = StatevectorSampler(seed=seed)
        pub_res = sampler.run([circuit], shots=shots).result()[0]
        return pub_res.join_data().get_counts()


def best_feasible_route(counts: dict[str, int], q: np.ndarray, routes: list[Route]):
    ranked = sorted(counts.items(), key=lambda item: qubo_energy(item[0], q))
    for bitstring, frequency in ranked:
        bits = [int(b) for b in bitstring[::-1]]
        if sum(bits) == 1:
            return routes[bits.index(1)], bitstring, frequency
    return None, None, 0


def run_six_node_demo(shots: int = SHOTS, depth: int = DEPTH, seed: int = SEED, png_path: str | None = None):
    topo, graph = build_six_node_network()
    classical = dijkstra_baseline(graph, 0, 5)
    routes = enumerate_candidate_routes(graph, 0, 5, limit=4)
    q, penalty = build_one_hot_qubo(routes)

    rng = np.random.default_rng(seed)

    def objective(theta: np.ndarray) -> float:
        gammas, betas = theta[:depth], theta[depth:]
        circuit = qaoa_circuit(q, gammas, betas)
        counts = sample_circuit_counts(circuit, shots=shots, seed=int(rng.integers(0, 2**31 - 1)))
        total = sum(counts.values())
        return sum(qubo_energy(bits, q) * cnt for bits, cnt in counts.items()) / total

    initial = rng.uniform(0.0, np.pi, size=2 * depth)
    res = minimize(objective, initial, method="COBYLA", options={"maxiter": 35, "rhobeg": 0.5, "tol": 1e-2})
    final_circuit = qaoa_circuit(q, res.x[:depth], res.x[depth:])
    counts = sample_circuit_counts(final_circuit, shots=shots, seed=seed)
    chosen_route, chosen_bits, freq = best_feasible_route(counts, q, routes)

    if png_path:
        export_topology_png(topo, out_path=png_path)

    return dict(
        topology=topo,
        classical=classical,
        routes=routes,
        penalty=penalty,
        circuit=final_circuit,
        route=chosen_route,
        bitstring=chosen_bits,
        frequency=freq,
        best_energy=float(res.fun),
    )


def main():
    parser = argparse.ArgumentParser(description="QuantumFlow 6-node congestion routing demo (A->F)")
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--png", type=str, default=None, help="Optional path to export topology PNG")
    args = parser.parse_args()

    out = run_six_node_demo(shots=args.shots, depth=args.depth, png_path=args.png)
    topo = out["topology"]
    labels = {nid: n.name for nid, n in topo.nodes.items()}
    print(f"Dijkstra baseline: {' -> '.join(labels[i] for i in out['classical'].nodes)} | cost={out['classical'].cost:.3f}")
    if out["route"]:
        print(f"QAOA route       : {' -> '.join(labels[i] for i in out['route'].nodes)} | cost={out['route'].cost:.3f}")
        print(f"Bitstring: {out['bitstring']} | observed {out['frequency']} shots")
    print(f"Circuit gates: {dict(out['circuit'].count_ops())}")


if __name__ == "__main__":
    main()
