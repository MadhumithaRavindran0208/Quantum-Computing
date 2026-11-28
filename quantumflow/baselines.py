"""
Unified Classical Routing Baselines and Exact Solvers for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Baselines:
1. Dijkstra's Algorithm (Static independent shortest path)
2. Congestion-Aware Greedy (Sequential largest-demand-first with dynamic residual penalty)
3. Exact Ground-Truth MILP Solver (SciPy HiGHS over candidate paths)
4. Exact Brute-Force QUBO Ground-State Solver (Global minimum of 2^n state space)
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Any, Union
import time
import numpy as np
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds

from quantumflow.network_model import edge_key, path_edges
from quantumflow.qubo_builder import Qubo, path_lat, DEFAULT_LAM2, DEFAULT_MU


@dataclass
class BaselineResult:
    """Standardized result structure for classical solvers."""
    algorithm_name: str
    paths: Optional[List[List[int]]]
    execution_time_s: float
    is_feasible: bool
    objective_value: float
    extra_data: Dict[str, Any]


def dijkstra(G: nx.Graph, flows: List[Any]) -> List[List[int]]:
    """
    Computes independent shortest-path routes per traffic flow based solely
    on static link propagation latencies, disregarding shared capacity contention.
    """
    weight_key = "lat" if any("lat" in d for _, _, d in G.edges(data=True)) else "latency"
    if not any(weight_key in d for _, _, d in G.edges(data=True)):
        weight_key = "weight"

    plans = []
    for f in flows:
        s = f[0] if isinstance(f, tuple) else f.source
        t = f[1] if isinstance(f, tuple) else f.destination
        plans.append(nx.shortest_path(G, s, t, weight=weight_key))
    return plans


def greedy(G: nx.Graph, flows: List[Any]) -> List[List[int]]:
    """
    Greedy sequential routing algorithm (Source B implementation):
    Allocates flows in descending order of demand (largest demand first).
    Link traversal weight dynamically increases with load and jumps by +1000
    if residual capacity is strictly less than flow demand.
    """
    weight_key = "lat" if any("lat" in d for _, _, d in G.edges(data=True)) else "latency"
    cap_key = "cap" if any("cap" in d for _, _, d in G.edges(data=True)) else "capacity"

    load = defaultdict(float)
    out: List[Optional[List[int]]] = [None] * len(flows)

    # Sort flow indices by demand descending
    def get_demand(idx: int) -> float:
        return float(flows[idx][2] if isinstance(flows[idx], tuple) else flows[idx].demand)

    sorted_indices = sorted(range(len(flows)), key=lambda i: -get_demand(i))

    for i in sorted_indices:
        s = flows[i][0] if isinstance(flows[i], tuple) else flows[i].source
        t = flows[i][1] if isinstance(flows[i], tuple) else flows[i].destination
        d = get_demand(i)

        def dynamic_weight(a: int, b: int, attr: Dict[str, Any]) -> float:
            e = edge_key(a, b)
            lat = float(attr.get(weight_key, 5.0))
            cap = float(attr.get(cap_key, 50.0))
            curr_load = load[e]
            penalty = 1000.0 if (cap - curr_load < d) else 0.0
            return lat * (1.0 + curr_load / cap) + penalty

        path = nx.shortest_path(G, s, t, weight=dynamic_weight)
        out[i] = path
        for e in path_edges(path):
            load[e] += d

    return [p for p in out if p is not None]


def milp_solver(
    G: nx.Graph,
    flows: List[Any],
    paths: List[List[List[int]]],
    lnorm: float,
    lam2: float = DEFAULT_LAM2,
    mu: float = DEFAULT_MU
) -> List[List[int]]:
    """
    Exact Ground-Truth Multi-Commodity Path Optimizer formulated as a
    Mixed-Integer Linear Program (MILP) solved via SciPy HiGHS.
    
    Variables:
        x_{f, p}: binary selection variables (n)
        slack_e: capacity overload slack variables (m)
        z: max link utilization scalar (1)
    """
    vs = [(f, p) for f, ps in enumerate(paths) for p in range(len(ps))]
    n = len(vs)
    edges = sorted(tuple(sorted(e)) for e in G.edges)
    m = len(edges)

    cap_key = "cap" if any("cap" in d for _, _, d in G.edges(data=True)) else "capacity"

    # Objective coefficients c: [latency/lnorm for x, lam2/cap for slack, mu for z]
    c_x = [path_lat(G, paths[f][p]) / lnorm for f, p in vs]
    c_slack = [lam2 / float(G.edges[e].get(cap_key, 50.0)) for e in edges]
    c = np.r_[c_x, c_slack, mu]

    num_vars = n + m + 1
    A_eq = np.zeros((len(flows), num_vars))
    A_cap = np.zeros((m, num_vars))
    A_z = np.zeros((m, num_vars))

    demands = [float(flows[f][2] if isinstance(flows[f], tuple) else flows[f].demand) for f, _ in vs]

    for i, (f, p) in enumerate(vs):
        A_eq[f, i] = 1.0
        for e in path_edges(paths[f][p]):
            r = edges.index(e)
            cap = float(G.edges[e].get(cap_key, 50.0))
            A_cap[r, i] += demands[i]
            A_z[r, i] += demands[i] / cap

    for r, e in enumerate(edges):
        A_cap[r, n + r] = -1.0  # slack variable

    A_z[:, -1] = -1.0  # min-max utilization z

    caps = [float(G.edges[e].get(cap_key, 50.0)) for e in edges]

    cons = [
        LinearConstraint(A_eq, 1.0, 1.0),
        LinearConstraint(A_cap, -np.inf, caps),
        LinearConstraint(A_z, -np.inf, 0.0)
    ]

    res = milp(
        c=c,
        constraints=cons,
        integrality=np.r_[np.ones(n), np.zeros(m + 1)],
        bounds=Bounds(0, np.r_[np.ones(n), np.full(m + 1, np.inf)])
    )

    if not res.success:
        raise RuntimeError(f"MILP solver failed: {res.message}")

    return [
        paths[f][max(range(len(paths[f])), key=lambda p: res.x[vs.index((f, p))])]
        for f in range(len(flows))
    ]


def brute_force_qubo(qubo: Qubo) -> Tuple[List[List[int]], int, float]:
    """
    Exact brute-force ground-state solver for QUBO instances.
    Evaluates all 2^n basis states and decodes the provable global ground state.
    
    Returns:
        Tuple of (assigned_paths, best_bitstring_int, ground_state_energy)
    """
    all_energies = qubo.compute_all_energies()
    sorted_indices = np.argsort(all_energies)

    # Search for lowest-energy state satisfying exactly-one-path constraint
    for best_idx in sorted_indices:
        paths, ok, _ = qubo.decode(int(best_idx))
        if ok and paths is not None:
            return paths, int(best_idx), float(all_energies[best_idx])

    # Fallback to unconstrained minimum if no one-hot state exists
    best_overall = int(sorted_indices[0])
    fallback_paths = [qubo.paths[f][0] for f in range(len(qubo.paths))]
    return fallback_paths, best_overall, float(all_energies[best_overall])


# Backwards compatibility class wrappers
class DijkstraRouter:
    def solve(self, G, flows, paths=None, lnorm=None):
        t0 = time.perf_counter()
        p = dijkstra(G, flows)
        return BaselineResult("Dijkstra", p, time.perf_counter() - t0, True, 0.0, {})

class CongestionAwareRouter:
    def solve(self, G, flows, paths=None, lnorm=None):
        t0 = time.perf_counter()
        p = greedy(G, flows)
        return BaselineResult("Greedy", p, time.perf_counter() - t0, True, 0.0, {})

class MILPRouter:
    def solve(self, G, flows, paths, lnorm):
        t0 = time.perf_counter()
        p = milp_solver(G, flows, paths, lnorm)
        return BaselineResult("MILP", p, time.perf_counter() - t0, True, 0.0, {})
