"""
Unified Multi-Seed Benchmarking Engine for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Executes all classical and quantum solvers on identical network instances,
collects runtime, telemetry, and solution metrics, and supports multi-seed
statistical evaluation across standard scenarios.
"""

import json
import os
import time
from typing import List, Dict, Tuple, Optional, Any, Sequence
import numpy as np
import pandas as pd
import networkx as nx

from quantumflow.network_model import NetworkTopology, candidate_paths
from quantumflow.qubo_builder import build_qubo
from quantumflow.qaoa_backends import get_qaoa_backend
from quantumflow.baselines import dijkstra, greedy, milp_solver, brute_force_qubo
from quantumflow.evaluator import evaluate, compute_hop_counts

SOLVERS = ["Dijkstra", "Greedy", "MILP", "Exact (QUBO brute force)", "QAOA"]


def load_scenarios_json(json_path: str = "data/scenarios.json") -> List[Dict[str, Any]]:
    """Load canonical scenarios from data/scenarios.json into ready-to-solve scenario dicts."""
    with open(json_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    scenarios: List[Dict[str, Any]] = []
    for entry in payload.get("scenarios", []):
        topo_desc = str(entry.get("topology", "")).lower()
        if "nsfnet" in topo_desc:
            topo = NetworkTopology.create_nsfnet()
        elif "diamond" in topo_desc or "6 node" in topo_desc:
            topo = NetworkTopology.create_bottleneck_diamond()
        else:
            topo = NetworkTopology.create_8node_mesh()
        G = topo.to_networkx(active_only=True)
        flows = [(int(f["source"]), int(f["destination"]), float(f["demand"])) for f in entry.get("flows", [])]
        scenarios.append({
            "id": entry.get("id", entry.get("name", "json_scenario")),
            "name": entry.get("id", entry.get("name", "json_scenario")),
            "display_name": entry.get("name", entry.get("id", "json_scenario")),
            "topology": entry.get("topology", topo.name),
            "G": G,
            "flows": flows,
        })
    return scenarios


def run_instance(
    sc: Dict[str, Any],
    k: int = 3,
    reps: int = 3,
    seed: int = 0,
    maxiter: int = 150,
    restarts: int = 3,
    backend: str = "ansatz",
    shots: int = 2048,
    optimizer: str = "COBYLA",
    solvers: Optional[Sequence[str]] = None,
    dual_stage: bool = False,
    execution_backend: Optional[Any] = None,
    noise_rate: float = 0.03,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Run every solver on a single scenario instance with identical inputs, time and score each.
    Set `dual_stage=True` to additionally execute Phase-2 parameter-bound sampling on `execution_backend`
    (or offline GenericBackendV2 hardware emulator) without re-invoking the classical optimizer.
    """
    G, flows = sc["G"], sc["flows"]
    t0 = time.perf_counter()
    paths = candidate_paths(G, flows, k)
    qubo = build_qubo(G, flows, paths)
    t_pre = time.perf_counter() - t0

    active_solvers = list(solvers) if solvers is not None else list(SOLVERS)
    plans: Dict[str, Optional[List[List[int]]]] = {}
    times: Dict[str, float] = {}
    extra: Dict[str, Dict[str, Any]] = {}

    # 1. Classical Baselines
    for name, fn in [
        ("Dijkstra", lambda: dijkstra(G, flows)),
        ("Greedy", lambda: greedy(G, flows)),
        ("MILP", lambda: milp_solver(G, flows, paths, qubo.lnorm))
    ]:
        if name in active_solvers:
            t_start = time.perf_counter()
            plans[name] = fn()
            times[name] = time.perf_counter() - t_start
            extra[name] = {"execution_stage": "classical"}

    # 2. Exact QUBO Brute Force Solver
    if "Exact (QUBO brute force)" in active_solvers or "Exact" in active_solvers:
        bf_key = "Exact (QUBO brute force)" if "Exact (QUBO brute force)" in active_solvers else "Exact"
        t_start = time.perf_counter()
        bf_paths, bf_int, bf_energy = brute_force_qubo(qubo)
        times[bf_key] = time.perf_counter() - t_start
        plans[bf_key] = bf_paths
        extra[bf_key] = {"execution_stage": "exact_ground_truth"}

    qa_res = None
    dual_res = None
    # 3. QAOA Optimization
    if "QAOA" in active_solvers or dual_stage:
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
            execution_stage="simulator_output",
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
    for name in active_solvers:
        row = dict(
            scenario=sc.get("name", "custom"),
            seed=seed,
            n_flows=len(flows),
            solver=name,
            time_s=times[name]
        )
        if plans[name] is None:
            row.update(
                avg_latency=np.nan, worst_latency=np.nan, max_util=np.nan,
                mean_util=np.nan, util_variance=np.nan, overloaded_links=999,
                feasible=False, total_cost=np.nan, hop_count=np.nan, no_valid_sample=True
            )
        else:
            metrics = evaluate(G, flows, plans[name], qubo.lnorm)
            row.update(metrics)
            row["hop_count"] = compute_hop_counts(plans[name])["avg_hops"]
            row["no_valid_sample"] = False

        row.update(extra.get(name, {}))
        rows.append(row)

    # Optional Phase 2 Dual-Stage Hardware Comparison
    if dual_stage:
        from quantumflow.hardware_interface import QuantumExecutionManager, ExecutionMode
        mgr = QuantumExecutionManager(
            mode=ExecutionMode.DUAL_STAGE,
            training_backend=ExecutionMode.STATEVECTOR,
            execution_backend=execution_backend,
        )
        dual_res = mgr.run_dual_stage(
            qubo,
            scenario=sc,
            reps=reps,
            seed=seed,
            maxiter=maxiter,
            restarts=restarts,
            shots=shots,
            execution_backend=execution_backend,
            noise_rate=noise_rate,
        )
        hw = dual_res.hw_result
        comp = dual_res.comparison_metrics
        hw_paths = hw.get("paths")
        hw_row = dict(
            scenario=sc.get("name", "custom"),
            seed=seed,
            n_flows=len(flows),
            solver="QAOA (Hardware)",
            backend=dual_res.execution_backend,
            execution_stage="hardware_output",
            time_s=float(hw.get("time_s", 0.0)),
            n_qubits=int(hw.get("n_qubits", len(qubo.Q))),
            depth=int(hw.get("depth", 0)),
            nfev=0,
            valid_sample_frac=float(hw.get("valid_sample_frac", 0.0)),
            p_ground=float(hw.get("p_ground", 0.0)),
            energy_gap=comp["sim_hw_energy_gap"],
            sim_hw_energy_gap=comp["sim_hw_energy_gap"],
            distribution_fidelity=comp["distribution_fidelity"],
            bitstring_overlap=comp["bitstring_overlap"],
            simulator_output_cost=comp["sim_cost"],
            simulator_output_latency=comp["sim_avg_latency"],
            simulator_output_hop_count=comp["sim_hop_count"],
            simulator_output_feasible=comp["sim_feasible"],
            simulator_output_time_s=comp["sim_time_s"],
            hardware_output_cost=comp["hw_cost"],
            hardware_output_latency=comp["hw_avg_latency"],
            hardware_output_hop_count=comp["hw_hop_count"],
            hardware_output_feasible=comp["hw_feasible"],
            hardware_output_time_s=comp["hw_time_s"],
        )
        if hw_paths is None:
            hw_row.update(
                avg_latency=np.nan, worst_latency=np.nan, max_util=np.nan,
                mean_util=np.nan, util_variance=np.nan, overloaded_links=999,
                feasible=False, total_cost=np.nan, hop_count=np.nan, no_valid_sample=True,
            )
        else:
            hw_row.update(evaluate(G, flows, hw_paths, qubo.lnorm))
            hw_row["hop_count"] = compute_hop_counts(hw_paths)["avg_hops"]
            hw_row["no_valid_sample"] = False

        # Annotate simulator row with dual-stage paired comparison columns too
        for r in rows:
            if r["solver"] == "QAOA":
                r.update(
                    sim_hw_energy_gap=comp["sim_hw_energy_gap"],
                    distribution_fidelity=comp["distribution_fidelity"],
                    bitstring_overlap=comp["bitstring_overlap"],
                    simulator_output_cost=comp["sim_cost"],
                    simulator_output_latency=comp["sim_avg_latency"],
                    simulator_output_hop_count=comp["sim_hop_count"],
                    simulator_output_feasible=comp["sim_feasible"],
                    simulator_output_time_s=comp["sim_time_s"],
                    hardware_output_cost=comp["hw_cost"],
                    hardware_output_latency=comp["hw_avg_latency"],
                    hardware_output_hop_count=comp["hw_hop_count"],
                    hardware_output_feasible=comp["hw_feasible"],
                    hardware_output_time_s=comp["hw_time_s"],
                )
        rows.append(hw_row)

    qaoa_dict = None
    if qa_res is not None:
        qaoa_dict = dict(
            E=qa_res.all_energies,
            theta=np.asarray(qa_res.optimal_theta if qa_res.optimal_theta else list(qa_res.optimal_beta) + list(qa_res.optimal_gamma), dtype=float),
            optimal_theta=qa_res.optimal_theta,
            optimal_gamma=qa_res.optimal_gamma,
            optimal_beta=qa_res.optimal_beta,
            history=qa_res.history,
            nfev=qa_res.nfev,
        )

    artifacts = dict(
        plans=plans,
        qaoa=qa_res,
        qaoa_dict=qaoa_dict,
        dual_stage=dual_res,
        qubo=qubo,
        paths=paths,
        times=times,
        sc=sc
    )
    return rows, artifacts


def run_dual_stage_scenarios_json(
    json_path: str = "data/scenarios.json",
    k: int = 3,
    reps: int = 3,
    seeds: Sequence[int] = (0, 1, 2),
    maxiter: int = 100,
    restarts: int = 2,
    shots: int = 2048,
    execution_backend: Optional[Any] = None,
    noise_rate: float = 0.03,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Evaluate every canonical scenario in data/scenarios.json under Dual-Stage execution
    (Phase 1 simulator training -> Phase 2 parameter-bound hardware sampling).

    Returns:
        (solver_rows, dual_stage_comparison_rows)
    """
    scenarios = load_scenarios_json(json_path=json_path)
    solver_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []

    for sc in scenarios:
        for s in seeds:
            inst_rows, art = run_instance(
                sc,
                k=k,
                reps=reps,
                seed=int(s),
                maxiter=maxiter,
                restarts=restarts,
                shots=shots,
                dual_stage=True,
                execution_backend=execution_backend,
                noise_rate=noise_rate,
            )
            solver_rows.extend(inst_rows)
            dual = art["dual_stage"]
            comp = dual.comparison_metrics
            pair_rows.append({
                "scenario_id": sc["id"],
                "scenario_name": sc["display_name"],
                "topology": sc["topology"],
                "seed": int(s),
                "n_flows": len(sc["flows"]),
                "training_backend": dual.training_backend,
                "execution_backend": dual.execution_backend,
                "simulator_output_cost": comp["sim_cost"],
                "simulator_output_avg_latency": comp["sim_avg_latency"],
                "simulator_output_hop_count": comp["sim_hop_count"],
                "simulator_output_feasible": comp["sim_feasible"],
                "simulator_output_valid_sample_frac": comp["sim_valid_sample_frac"],
                "simulator_output_time_s": comp["sim_time_s"],
                "hardware_output_cost": comp["hw_cost"],
                "hardware_output_avg_latency": comp["hw_avg_latency"],
                "hardware_output_hop_count": comp["hw_hop_count"],
                "hardware_output_feasible": comp["hw_feasible"],
                "hardware_output_valid_sample_frac": comp["hw_valid_sample_frac"],
                "hardware_output_time_s": comp["hw_time_s"],
                "sim_expectation": comp["sim_expectation"],
                "hw_expectation": comp["hw_expectation"],
                "sim_hw_energy_gap": comp["sim_hw_energy_gap"],
                "distribution_fidelity": comp["distribution_fidelity"],
                "bitstring_overlap": comp["bitstring_overlap"],
                "approx_ratio_degradation": comp["approx_ratio_degradation"],
                "cost_degradation": comp["cost_degradation"],
                "path_match": comp["path_match"],
            })

    return solver_rows, pair_rows
