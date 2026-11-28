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
