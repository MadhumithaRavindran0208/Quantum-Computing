"""
Unified Scientific Metrics and Common Evaluator for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Every solver's routing solution is scored by the exact same physical network evaluator:
- Path propagation latency & queuing delay model: latency * (1 + utilization)
- Peak and mean link utilization
- Load variance across active links
- Overloaded link count and true capacity feasibility
- Total routing cost
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import networkx as nx
from quantumflow.network_model import edge_key, path_edges
from quantumflow.qubo_builder import DEFAULT_MU, DEFAULT_LAM2


@dataclass
class SolutionMetrics:
    """Standardized quantitative metrics across all routing algorithms."""
    algorithm_name: str
    avg_latency: float
    worst_latency: float
    max_util: float
    mean_util: float
    util_variance: float
    overloaded_links: int
    feasible: bool
    total_cost: float
    time_s: float
    no_valid_sample: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def peak_congestion(self) -> float:
        return self.max_util

    @property
    def utilization_std(self) -> float:
        return float(np.sqrt(max(0.0, self.util_variance)))

    @property
    def capacity_satisfaction_rate(self) -> float:
        if self.feasible:
            return 100.0
        return float(max(0.0, 100.0 - self.overloaded_links * 25.0))

    @property
    def approximation_ratio(self) -> float:
        return float(self.extra.get("approximation_ratio", 1.0))

    @property
    def optimality_gap_percent(self) -> float:
        return float(self.extra.get("optimality_gap_percent", 0.0))

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "solver": self.algorithm_name,
            "avg_latency": round(self.avg_latency, 4),
            "worst_latency": round(self.worst_latency, 4),
            "max_util": round(self.max_util, 4),
            "mean_util": round(self.mean_util, 4),
            "util_variance": round(self.util_variance, 6),
            "overloaded_links": self.overloaded_links,
            "feasible": self.feasible,
            "total_cost": round(self.total_cost, 4),
            "time_s": round(self.time_s, 6),
            "no_valid_sample": self.no_valid_sample
        }
        d.update(self.extra)
        return d


def evaluate(
    G: nx.Graph,
    flows: List[Any],
    paths: Optional[List[List[int]]],
    lnorm: float,
    mu: float = DEFAULT_MU,
    lam2: float = DEFAULT_LAM2
) -> Dict[str, Any]:
    """
    Common evaluator scoring any routing solution by the identical physical network model.
    
    Delay model:
        Per-link delay = propagation_latency * (1.0 + link_utilization).
        
    Total cost:
        cost = sum(propagation_latencies) / lnorm
             + mu * sum(utilization^2)
             + lam2 * sum(max(0, utilization - 1))
    """
    if paths is None:
        return dict(
            avg_latency=np.nan, worst_latency=np.nan, max_util=np.nan,
            mean_util=np.nan, util_variance=np.nan, overloaded_links=999,
            feasible=False, total_cost=np.nan
        )

    cap_key = "cap" if any("cap" in d for _, _, d in G.edges(data=True)) else "capacity"
    lat_key = "lat" if any("lat" in d for _, _, d in G.edges(data=True)) else "latency"

    load = {edge_key(*e): 0.0 for e in G.edges}
    for flow, p in zip(flows, paths):
        d = float(flow[2] if isinstance(flow, tuple) else flow.demand)
        for e in path_edges(p):
            if e in load:
                load[e] += d

    u = {e: load[e] / float(G.edges[e].get(cap_key, 50.0)) for e in load}
    used = np.array([x for x in u.values() if x > 0])
    if len(used) == 0:
        used = np.array([0.0])

    # Per-flow delay model: propagation delay * (1 + link utilization)
    delay = [
        sum(float(G.edges[e].get(lat_key, 5.0)) * (1.0 + u[e]) for e in path_edges(p))
        for p in paths
    ]
    prop = [
        sum(float(G.edges[e].get(lat_key, 5.0)) for e in path_edges(p))
        for p in paths
    ]
    over = int(sum(x > 1.0 + 1e-9 for x in u.values()))

    total_cost = float(
        sum(prop) / lnorm
        + mu * sum(x * x for x in u.values())
        + lam2 * sum(max(0.0, x - 1.0) for x in u.values())
    )

    return dict(
        avg_latency=float(np.mean(delay)),
        worst_latency=float(np.max(delay)),
        max_util=float(used.max()),
        mean_util=float(used.mean()),
        util_variance=float(used.var()),
        overloaded_links=over,
        feasible=over == 0,
        total_cost=total_cost
    )


class RoutingEvaluator:
    """Preserves Source A evaluator class interface."""

    def __init__(self, mu: float = DEFAULT_MU, lam2: float = DEFAULT_LAM2):
        self.mu = mu
        self.lam2 = lam2

    def evaluate(
        self,
        algorithm_name: str,
        topology: Any,
        flows: List[Any],
        routes: Any,
        execution_time: float,
        milp_cost: Optional[float] = None
    ) -> SolutionMetrics:
        G = topology.to_networkx(active_only=True) if hasattr(topology, "to_networkx") else topology

        # Normalize routes to list of node paths
        if isinstance(routes, dict):
            paths = [
                routes[f.flow_id].nodes if hasattr(routes[f.flow_id], "nodes") else routes[f.flow_id]
                for f in flows if (f.flow_id if hasattr(f, "flow_id") else 0) in routes
            ]
        else:
            paths = routes

        all_lat = [
            sum(float(G.edges[e].get("lat", G.edges[e].get("latency", 5.0))) for e in path_edges(p))
            for p in paths
        ] if paths else [1.0]
        lnorm = max(all_lat) if all_lat and max(all_lat) > 0 else 1.0

        res = evaluate(G, flows, paths, lnorm, mu=self.mu, lam2=self.lam2)
        return SolutionMetrics(
            algorithm_name=algorithm_name,
            avg_latency=res["avg_latency"],
            worst_latency=res["worst_latency"],
            max_util=res["max_util"],
            mean_util=res["mean_util"],
            util_variance=res["util_variance"],
            overloaded_links=res["overloaded_links"],
            feasible=res["feasible"],
            total_cost=res["total_cost"],
            time_s=execution_time
        )


@dataclass
class BenchmarkResult:
    """Aggregated comparative metrics across solvers for visualization."""
    scenario_name: str
    metrics: Dict[str, SolutionMetrics] = field(default_factory=dict)


def build_benchmark_result(rows: List[Dict[str, Any]], scenario_name: str = "custom") -> BenchmarkResult:
    """Convert run_instance() metric rows into a structured BenchmarkResult."""
    milp_cost = None
    for row in rows:
        if row.get("solver") == "MILP" and not np.isnan(row.get("total_cost", np.nan)):
            milp_cost = float(row["total_cost"])
            break
    if milp_cost is None:
        valid_costs = [float(r["total_cost"]) for r in rows if not np.isnan(r.get("total_cost", np.nan))]
        milp_cost = min(valid_costs) if valid_costs else 1.0

    metrics_map: Dict[str, SolutionMetrics] = {}
    for row in rows:
        solver = str(row.get("solver", "Unknown"))
        cost = float(row.get("total_cost", np.nan))
        if np.isnan(cost):
            approx_ratio = 0.0
            opt_gap = 100.0
        else:
            approx_ratio = float(cost / milp_cost) if abs(milp_cost) > 1e-9 else 1.0
            opt_gap = float(max(0.0, (cost - milp_cost) / abs(milp_cost) * 100.0)) if abs(milp_cost) > 1e-9 else 0.0

        metrics_map[solver] = SolutionMetrics(
            algorithm_name=solver,
            avg_latency=0.0 if np.isnan(row.get("avg_latency", 0.0)) else float(row.get("avg_latency", 0.0)),
            worst_latency=0.0 if np.isnan(row.get("worst_latency", 0.0)) else float(row.get("worst_latency", 0.0)),
            max_util=1.0 if np.isnan(row.get("max_util", 0.0)) else float(row.get("max_util", 0.0)),
            mean_util=0.0 if np.isnan(row.get("mean_util", 0.0)) else float(row.get("mean_util", 0.0)),
            util_variance=0.0 if np.isnan(row.get("util_variance", 0.0)) else float(row.get("util_variance", 0.0)),
            overloaded_links=int(row.get("overloaded_links", 0)),
            feasible=bool(row.get("feasible", False)),
            total_cost=0.0 if np.isnan(cost) else cost,
            time_s=float(row.get("time_s", 0.0)),
            no_valid_sample=bool(row.get("no_valid_sample", False)),
            extra={
                "approximation_ratio": approx_ratio,
                "optimality_gap_percent": opt_gap,
            },
        )
    return BenchmarkResult(scenario_name=scenario_name, metrics=metrics_map)


def compute_hop_counts(paths: Any) -> Dict[str, float]:
    """Compute total and average hop count for decoded routing paths."""
    if not paths:
        return {"total_hops": 0, "avg_hops": 0.0}
    if isinstance(paths, dict):
        seq = [v.nodes if hasattr(v, "nodes") else v for v in paths.values()]
    else:
        seq = list(paths)
    if not seq:
        return {"total_hops": 0, "avg_hops": 0.0}
    hops = [max(0, len(p) - 1) for p in seq if p]
    if not hops:
        return {"total_hops": 0, "avg_hops": 0.0}
    return {"total_hops": int(sum(hops)), "avg_hops": float(sum(hops) / len(hops))}


def _extract_qaoa_fields(res: Any) -> Dict[str, Any]:
    """Normalize dict or QAOAResult fields uniformly for simulator-vs-hardware comparison."""
    if isinstance(res, dict):
        probs = np.asarray(res.get("probs", res.get("probabilities", [])), dtype=float)
        expectation = float(res.get("expectation", res.get("expected_energy", 0.0)))
        paths = res.get("paths", res.get("decoded_paths"))
        valid_frac = float(res.get("valid_sample_frac", 0.0))
        approx_ratio = res.get("approx_ratio")
        p_ground = float(res.get("p_ground", 0.0))
        time_s = float(res.get("time_s", res.get("execution_time_s", 0.0)))
        strict_feas = bool(res.get("is_strictly_feasible", paths is not None))
        E = res.get("E", res.get("all_energies"))
        chosen = res.get("chosen", res.get("chosen_int"))
    else:
        probs = np.asarray(getattr(res, "probabilities", []), dtype=float)
        expectation = float(getattr(res, "expected_energy", 0.0))
        paths = getattr(res, "decoded_paths", None)
        valid_frac = float(getattr(res, "valid_sample_frac", 0.0))
        approx_ratio = None
        p_ground = float(getattr(res, "p_ground", 0.0))
        time_s = float(getattr(res, "execution_time_s", 0.0))
        strict_feas = bool(getattr(res, "is_strictly_feasible", paths is not None))
        E = getattr(res, "all_energies", None)
        chosen = getattr(res, "chosen_int", None)

    if probs.size > 0 and probs.sum() > 0:
        probs = probs / probs.sum()

    if approx_ratio is None:
        if E is not None and chosen is not None:
            e_arr = np.asarray(E, dtype=float)
            e_min, e_max = float(e_arr.min()), float(e_arr.max())
            denom = e_max - e_min
            approx_ratio = float((e_max - e_arr[int(chosen)]) / denom) if denom > 1e-9 else 1.0
        else:
            approx_ratio = 0.0

    return {
        "probs": probs,
        "expectation": expectation,
        "paths": paths,
        "valid_sample_frac": valid_frac,
        "approx_ratio": float(approx_ratio),
        "p_ground": p_ground,
        "time_s": time_s,
        "strict_feasible": strict_feas,
    }


def _evaluate_stage_metrics(stage: Dict[str, Any], scenario: Any, lnorm_override: Optional[float] = None) -> Dict[str, Any]:
    """Compute cost, latency, feasibility, and hop count for a single execution stage."""
    paths = stage["paths"]
    hop_info = compute_hop_counts(paths)
    if scenario is not None and paths is not None:
        if isinstance(scenario, dict):
            G = scenario.get("G", scenario.get("topology"))
            flows = scenario.get("flows", [])
            lnorm = lnorm_override or scenario.get("lnorm")
            mu = scenario.get("mu", DEFAULT_MU)
            lam2 = scenario.get("lam2", DEFAULT_LAM2)
        else:
            G = getattr(scenario, "G", None)
            flows = getattr(scenario, "flows", [])
            lnorm = lnorm_override or getattr(scenario, "lnorm", None)
            mu = getattr(scenario, "mu", DEFAULT_MU)
            lam2 = getattr(scenario, "lam2", DEFAULT_LAM2)
        if G is not None and flows:
            if not lnorm:
                all_lat = [
                    sum(float(G.edges[e].get("lat", G.edges[e].get("latency", 5.0))) for e in path_edges(p))
                    for p in paths
                ]
                lnorm = max(all_lat) if all_lat and max(all_lat) > 0 else 1.0
            ev = evaluate(G, flows, paths, lnorm, mu=mu, lam2=lam2)
            return {
                "feasible": bool(ev["feasible"]),
                "total_cost": float(ev["total_cost"]),
                "avg_latency": float(ev["avg_latency"]),
                "hop_count": hop_info["avg_hops"],
                "total_hops": hop_info["total_hops"],
            }
    return {
        "feasible": bool(stage["strict_feasible"] and paths is not None),
        "total_cost": float("nan"),
        "avg_latency": float("nan"),
        "hop_count": hop_info["avg_hops"],
        "total_hops": hop_info["total_hops"],
    }


def compare_simulator_vs_hardware(
    sim_result: Any,
    hw_result: Any,
    scenario: Optional[Any] = None,
    lnorm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Quantify the simulation-to-hardware gap across expectation energy, probability
    distribution fidelity/overlap, valid-shot feasibility, routing cost, and hop counts.
    """
    sim = _extract_qaoa_fields(sim_result)
    hw = _extract_qaoa_fields(hw_result)

    p, q = sim["probs"], hw["probs"]
    if p.size > 0 and p.size == q.size:
        bhattacharyya = float(np.sum(np.sqrt(np.clip(p, 0.0, None) * np.clip(q, 0.0, None))))
        distribution_fidelity = float(min(1.0, bhattacharyya ** 2))
        bitstring_overlap = float(max(0.0, 1.0 - 0.5 * np.sum(np.abs(p - q))))
    else:
        distribution_fidelity = 0.0
        bitstring_overlap = 0.0

    sim_net = _evaluate_stage_metrics(sim, scenario, lnorm_override=lnorm)
    hw_net = _evaluate_stage_metrics(hw, scenario, lnorm_override=lnorm)

    sim_hw_energy_gap = float(hw["expectation"] - sim["expectation"])
    approx_ratio_degradation = float(sim["approx_ratio"] - hw["approx_ratio"])
    valid_sample_rate_gap = float(sim["valid_sample_frac"] - hw["valid_sample_frac"])

    if not np.isnan(sim_net["total_cost"]) and not np.isnan(hw_net["total_cost"]):
        cost_degradation = float(hw_net["total_cost"] - sim_net["total_cost"])
    else:
        cost_degradation = float("nan")

    path_match = bool(sim["paths"] is not None and hw["paths"] is not None and sim["paths"] == hw["paths"])

    return {
        "sim_expectation": sim["expectation"],
        "hw_expectation": hw["expectation"],
        "sim_hw_energy_gap": sim_hw_energy_gap,
        "abs_energy_gap": float(abs(sim_hw_energy_gap)),
        "distribution_fidelity": distribution_fidelity,
        "bitstring_overlap": bitstring_overlap,
        "sim_p_ground": sim["p_ground"],
        "hw_p_ground": hw["p_ground"],
        "sim_approx_ratio": sim["approx_ratio"],
        "hw_approx_ratio": hw["approx_ratio"],
        "approx_ratio_degradation": approx_ratio_degradation,
        "sim_valid_sample_frac": sim["valid_sample_frac"],
        "hw_valid_sample_frac": hw["valid_sample_frac"],
        "valid_sample_rate_gap": valid_sample_rate_gap,
        "sim_feasible": sim_net["feasible"],
        "hw_feasible": hw_net["feasible"],
        "feasible_rate_delta": float(int(hw_net["feasible"]) - int(sim_net["feasible"])),
        "sim_cost": sim_net["total_cost"],
        "hw_cost": hw_net["total_cost"],
        "cost_degradation": cost_degradation,
        "sim_avg_latency": sim_net["avg_latency"],
        "hw_avg_latency": hw_net["avg_latency"],
        "sim_hop_count": sim_net["hop_count"],
        "hw_hop_count": hw_net["hop_count"],
        "sim_total_hops": sim_net["total_hops"],
        "hw_total_hops": hw_net["total_hops"],
        "path_match": path_match,
        "sim_time_s": sim["time_s"],
        "hw_time_s": hw["time_s"],
    }
