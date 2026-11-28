"""
Unified Multi-Seed Benchmarking Engine for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Executes all classical and quantum solvers on identical network instances,
collects runtime, telemetry, and solution metrics, and supports multi-seed
statistical evaluation across standard scenarios.
"""

import time
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import networkx as nx

from quantumflow.network_model import candidate_paths
from quantumflow.qubo_builder import build_qubo
from quantumflow.qaoa_backends import get_qaoa_backend
from quantumflow.baselines import dijkstra, greedy, milp_solver, brute_force_qubo
from quantumflow.evaluator import evaluate

SOLVERS = ["Dijkstra", "Greedy", "MILP", "Exact (QUBO brute force)", "QAOA"]


def run_instance(
    sc: Dict[str, Any],
    k: int = 3,
    reps: int = 3,
    seed: int = 0,
    maxiter: int = 150,
    restarts: int = 3,
    backend: str = "ansatz",
    shots: int = 2048,
    optimizer: str = "COBYLA"
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Run every solver on a single scenario instance with identical inputs, time and score each.
    
    Solvers:
        1. Dijkstra (Shortest path)
        2. Greedy (Congestion-aware sequential)
        3. MILP (Exact Mixed-Integer Linear Program via HiGHS)
        4. Exact (QUBO brute force ground-truth)
        5. QAOA (Selected backend)
        
    Returns:
        Tuple of (list_of_metric_rows, artifact_dict).
    """
    G, flows = sc["G"], sc["flows"]
    t0 = time.perf_counter()
    paths = candidate_paths(G, flows, k)
    qubo = build_qubo(G, flows, paths)
    t_pre = time.perf_counter() - t0

    plans: Dict[str, Optional[List[List[int]]]] = {}
    times: Dict[str, float] = {}
    extra: Dict[str, Dict[str, Any]] = {}

    # 1. Classical Baselines
    for name, fn in [
        ("Dijkstra", lambda: dijkstra(G, flows)),
        ("Greedy", lambda: greedy(G, flows)),
        ("MILP", lambda: milp_solver(G, flows, paths, qubo.lnorm))
    ]:
        t_start = time.perf_counter()
        plans[name] = fn()
        times[name] = time.perf_counter() - t_start

    # 2. Exact QUBO Brute Force Solver
    t_start = time.perf_counter()
    bf_paths, bf_int, bf_energy = brute_force_qubo(qubo)
    times["Exact (QUBO brute force)"] = time.perf_counter() - t_start
    plans["Exact (QUBO brute force)"] = bf_paths

    # 3. QAOA Optimization
    qaoa_backend_obj = get_qaoa_backend(backend)
    qa_res = qaoa_backend_obj.solve(
        qubo=qubo,
        reps=reps,
        seed=seed,
        maxiter=maxiter,
        restarts=restarts,
        shots=shots,
        optimizer=optimizer
    )
    plans["QAOA"] = qa_res.decoded_paths
    times["QAOA"] = qa_res.execution_time_s

    extra["QAOA"] = dict(
        backend=qa_res.backend_name,
        n_qubits=qa_res.num_qubits,
        depth=qa_res.circuit_depth,
        two_qubit_gates=qa_res.two_qubit_gate_count,
        nfev=qa_res.nfev,
        valid_sample_frac=qa_res.valid_sample_frac,
        p_ground=qa_res.p_ground,
        energy_gap=qa_res.energy_gap,
        qaoa_pre_s=t_pre
    )

    rows: List[Dict[str, Any]] = []
    for name in SOLVERS:
        row = dict(
            scenario=sc.get("name", "custom"),
            seed=seed,
            n_flows=len(flows),
            solver=name,
            time_s=times[name]
        )
        if plans[name] is None:
            # QAOA found no valid one-hot sample
            row.update(
                avg_latency=np.nan, worst_latency=np.nan, max_util=np.nan,
                mean_util=np.nan, util_variance=np.nan, overloaded_links=999,
                feasible=False, total_cost=np.nan, no_valid_sample=True
            )
        else:
            metrics = evaluate(G, flows, plans[name], qubo.lnorm)
            row.update(metrics)
            row["no_valid_sample"] = False

        row.update(extra.get(name, {}))
        rows.append(row)

    qaoa_dict = dict(
        E=qa_res.all_energies,
        theta=np.asarray(qa_res.optimal_theta if qa_res.optimal_theta else list(qa_res.optimal_beta) + list(qa_res.optimal_gamma), dtype=float),
        history=qa_res.history,
        nfev=qa_res.nfev,
    )

    artifacts = dict(
        plans=plans,
        qaoa=qa_res,
        qaoa_dict=qaoa_dict,
        qubo=qubo,
        paths=paths,
        times=times,
        sc=sc
    )
    return rows, artifacts
