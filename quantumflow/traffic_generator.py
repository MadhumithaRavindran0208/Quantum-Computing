"""
Unified Multi-Commodity Traffic Generation for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Supports both Source A's rich TrafficFlow dataclass and Source B's tuple format
with deterministic reproducibility via isolated random number generators.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Any
import random
import networkx as nx
from quantumflow.reproducibility import ExperimentReproducibility


@dataclass
class TrafficFlow:
    """
    Represents an active multi-commodity traffic demand requirement.
    
    Attributes:
        flow_id: Identifier for the flow.
        source: Ingress router node ID.
        destination: Egress router node ID.
        demand: Bandwidth demand (in Mbps / capacity units).
        name: Human-readable label.
        priority: Relative traffic priority (default 1).
    """
    flow_id: int
    source: int
    destination: int
    demand: float
    name: str = ""
    priority: int = 1

    def __post_init__(self):
        if not self.name:
            self.name = f"Flow-{self.flow_id} (R{self.source}->R{self.destination})"

    def to_tuple(self) -> Tuple[int, int, float]:
        """Convert to (src, dst, demand) tuple for Source B interoperability."""
        return (self.source, self.destination, self.demand)

    @classmethod
    def from_tuple(cls, flow_id: int, tup: Tuple[int, int, float]) -> "TrafficFlow":
        return cls(flow_id=flow_id, source=tup[0], destination=tup[1], demand=float(tup[2]))


def make_flows(
    G: nx.Graph,
    n: int,
    seed: int = 0,
    dmin: float = 4.0,
    dmax: float = 7.0
) -> List[Tuple[int, int, float]]:
    """
    Generate n distinct (src, dst, demand) flows deterministically from seed.
    Default demand range (4.0–7.0 units on 8.0–15.0 capacity links) induces
    realistic multi-flow bottleneck contention rather than unconstrained shortest paths.
    """
    rep = ExperimentReproducibility(master_seed=seed)
    rng = rep.get_traffic_python_rng()

    nodes = list(G.nodes)
    seen = set()
    flows: List[Tuple[int, int, float]] = []

    while len(flows) < n:
        s, t = rng.sample(nodes, 2)
        if (s, t) not in seen and (t, s) not in seen:
            seen.add((s, t))
            demand = float(rng.randint(int(dmin), int(dmax)))
            flows.append((s, t, demand))

    return flows


def generate_traffic_flows(
    topology: Any,
    preset: str = "default",
    num_flows: int = 3,
    min_demand: float = 15.0,
    max_demand: float = 30.0,
    seed: Optional[int] = 42
) -> List[TrafficFlow]:
    """
    Generate structured TrafficFlow instances for a given topology with presets.
    """
    topo_name = getattr(topology, "name", "").lower()
    rep = ExperimentReproducibility(master_seed=seed if seed is not None else 42)

    if "8-router" in topo_name or "mesh" in topo_name:
        G = topology.to_networkx(active_only=True) if hasattr(topology, "to_networkx") else topology
        tuple_flows = make_flows(G, n=num_flows, seed=seed if seed is not None else 0)
        return [TrafficFlow.from_tuple(i, tf) for i, tf in enumerate(tuple_flows)]

    elif "congestion" in topo_name or "6-node" in topo_name:
        demands_scale = 1.5 if preset in ("high_contention", "surge") else 1.0
        return [
            TrafficFlow(flow_id=0, source=0, destination=5, demand=7.0 * demands_scale, name="Flow-0 (A->F)"),
            TrafficFlow(flow_id=1, source=1, destination=4, demand=6.0 * demands_scale, name="Flow-1 (B->E)"),
            TrafficFlow(flow_id=2, source=0, destination=3, demand=6.0 * demands_scale, name="Flow-2 (A->D)"),
            TrafficFlow(flow_id=3, source=2, destination=5, demand=5.0 * demands_scale, name="Flow-3 (C->F)"),
        ]

    elif "diamond" in topo_name:
        if preset in ("default", "normal"):
            return [
                TrafficFlow(flow_id=0, source=0, destination=4, demand=28.0, name="Flow-0 (S1->D1)"),
                TrafficFlow(flow_id=1, source=1, destination=5, demand=28.0, name="Flow-1 (S2->D2)")
            ]
        elif preset in ("high_contention", "surge"):
            return [
                TrafficFlow(flow_id=0, source=0, destination=4, demand=32.0, name="Flow-0 (S1->D1 [Surge])"),
                TrafficFlow(flow_id=1, source=1, destination=5, demand=30.0, name="Flow-1 (S2->D2 [Surge])")
            ]

    elif "nsfnet" in topo_name:
        return [
            TrafficFlow(flow_id=0, source=0, destination=11, demand=38.0, name="Flow-0 (Seattle->New York)"),
            TrafficFlow(flow_id=1, source=1, destination=10, demand=38.0, name="Flow-1 (SF->Boston)"),
            TrafficFlow(flow_id=2, source=2, destination=13, demand=35.0, name="Flow-2 (LA->Miami)"),
            TrafficFlow(flow_id=3, source=5, destination=9,  demand=32.0, name="Flow-3 (Houston->Pittsburgh)")
        ]

    # Fallback to reproducible sampling
    nodes = list(topology.nodes.keys()) if hasattr(topology, "nodes") else list(topology.nodes)
    rng = rep.get_traffic_python_rng()
    flows = []
    seen = set()
    attempts = 0
    while len(flows) < num_flows and attempts < 200:
        attempts += 1
        s, t = rng.sample(nodes, 2)
        if (s, t) in seen:
            continue
        seen.add((s, t))
        d = round(rng.uniform(min_demand, max_demand), 1)
        flows.append(TrafficFlow(flow_id=len(flows), source=s, destination=t, demand=d))

    return flows


def inject_flow_demand_spike(
    flows: List[TrafficFlow],
    flow_id: int,
    multiplier: float = 1.6
) -> List[TrafficFlow]:
    """Simulate sudden demand burst / traffic surge on a specific flow."""
    updated = []
    for f in flows:
        if f.flow_id == flow_id:
            updated.append(TrafficFlow(
                flow_id=f.flow_id,
                source=f.source,
                destination=f.destination,
                demand=round(f.demand * multiplier, 1),
                name=f"{f.name} [SURGE x{multiplier}]",
                priority=f.priority
            ))
        else:
            updated.append(TrafficFlow(
                flow_id=f.flow_id,
                source=f.source,
                destination=f.destination,
                demand=f.demand,
                name=f.name,
                priority=f.priority
            ))
    return updated
