"""
Unified Network Topology and Dynamic State Management for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Integrates topologies from both Source A (NSFNet, Diamond, Ring, Grid) and
Source B (Fixed 8-router mesh with chords) along with dynamic link failure injection,
load tracking, and automated failure scenario construction.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any, Set
import copy
import networkx as nx
from quantumflow.reproducibility import ExperimentReproducibility, create_reproducible_suite

# Canonical edge key helper
def edge_key(u: int, v: int) -> Tuple[int, int]:
    """Returns canonical sorted undirected edge key (min, max)."""
    return (u, v) if u < v else (v, u)


def path_edges(path: List[int]) -> List[Tuple[int, int]]:
    """Convert sequence of node IDs into canonical undirected edge keys."""
    return [edge_key(a, b) for a, b in zip(path, path[1:])]


@dataclass
class Node:
    """Represents a router or switch in the network topology."""
    node_id: int
    name: str
    pos: Tuple[float, float] = (0.0, 0.0)

    def __hash__(self):
        return hash(self.node_id)


@dataclass
class Link:
    """
    Represents a communication link between two routers.
    
    Attributes:
        u: First endpoint router ID.
        v: Second endpoint router ID.
        capacity: Maximum bandwidth capacity (in Mbps / capacity units).
        latency: Base propagation latency (in ms).
        active: Operational status (True = operational, False = severed/failed).
        load: Current aggregate traffic load traversing this link.
    """
    u: int
    v: int
    capacity: float
    latency: float
    active: bool = True
    load: float = 0.0
    telemetry_weight: float = 1.0
    telemetry_jitter: float = 0.0

    @property
    def effective_latency(self) -> float:
        """Latency adjusted by telemetry link quality factor."""
        return self.latency * self.telemetry_weight + self.telemetry_jitter

    @property
    def edge_key(self) -> Tuple[int, int]:
        return edge_key(self.u, self.v)

    @property
    def utilization(self) -> float:
        if self.capacity <= 0:
            return 1.0 if self.load > 0 else 0.0
        return self.load / self.capacity

    @property
    def is_congested(self) -> bool:
        return self.utilization > 0.85

    @property
    def is_overloaded(self) -> bool:
        return self.load > self.capacity + 1e-9


class NetworkTopology:
    """
    Unified network topology graph managing routers, links, propagation latencies,
    capacities, dynamic failure states, and load assignments.
    """

    def __init__(self, name: str = "CustomTopology"):
        self.name = name
        self.nodes: Dict[int, Node] = {}
        self.links: Dict[Tuple[int, int], Link] = {}

    def add_node(self, node_id: int, name: Optional[str] = None, pos: Tuple[float, float] = (0.0, 0.0)) -> None:
        if name is None:
            name = f"R{node_id}"
        self.nodes[node_id] = Node(node_id=node_id, name=name, pos=pos)

    def add_link(
        self,
        u: int,
        v: int,
        capacity: float,
        latency: float,
        active: bool = True,
        telemetry_weight: float = 1.0,
        telemetry_jitter: float = 0.0,
    ) -> None:
        if u not in self.nodes or v not in self.nodes:
            raise ValueError(f"Both nodes {u} and {v} must exist before creating link.")
        key = edge_key(u, v)
        self.links[key] = Link(
            u=key[0],
            v=key[1],
            capacity=capacity,
            latency=latency,
            active=active,
            telemetry_weight=telemetry_weight,
            telemetry_jitter=telemetry_jitter,
        )

    def get_link(self, u: int, v: int) -> Optional[Link]:
        return self.links.get(edge_key(u, v))

    def inject_link_failure(self, u: int, v: int) -> bool:
        link = self.get_link(u, v)
        if link:
            link.active = False
            link.load = 0.0
            return True
        return False

    def restore_link(self, u: int, v: int) -> bool:
        link = self.get_link(u, v)
        if link:
            link.active = True
            return True
        return False

    def reset_loads(self) -> None:
        for link in self.links.values():
            link.load = 0.0

    def apply_flow_routing(self, flow_assignments: Dict[int, List[int]], flow_demands: Dict[int, float]) -> None:
        self.reset_loads()
        for flow_id, path in flow_assignments.items():
            demand = flow_demands.get(flow_id, 0.0)
            if not path or len(path) < 2:
                continue
            for i in range(len(path) - 1):
                link = self.get_link(path[i], path[i + 1])
                if link and link.active:
                    link.load += demand

    def to_networkx(self, active_only: bool = True) -> nx.Graph:
        G = nx.Graph()
        for node_id, node in self.nodes.items():
            G.add_node(node_id, name=node.name, pos=node.pos)
        for key, link in self.links.items():
            if not active_only or link.active:
                eff_lat = link.effective_latency
                G.add_edge(
                    link.u, link.v,
                    capacity=link.capacity,
                    cap=link.capacity,
                    latency=eff_lat,
                    lat=eff_lat,
                    base_latency=link.latency,
                    telemetry_weight=link.telemetry_weight,
                    active=link.active,
                    load=link.load,
                    weight=eff_lat
                )
        return G

    def clone(self) -> "NetworkTopology":
        return copy.deepcopy(self)

    # -------------------------------------------------------------------------
    # Built-in Topologies (Source A + Source B)
    # -------------------------------------------------------------------------

    @classmethod
    def create_8node_mesh(cls) -> "NetworkTopology":
        """
        Fixed 8-router mesh (ring + cross-chords) from Source B.
        Edge format: (u, v, latency_ms, capacity_units)
        """
        topo = cls(name="8-Router Mesh (Ring + Chords)")
        import math
        for i in range(8):
            angle = 2.0 * math.pi * i / 8.0
            pos = (round(math.cos(angle) * 1.5, 2), round(math.sin(angle) * 1.5, 2))
            topo.add_node(i, name=f"R{i}", pos=pos)

        # Edges from Source B: (u, v, latency, capacity)
        edges = [
            (0, 1, 2.0, 10.0), (1, 2, 2.0, 12.0), (2, 3, 2.0, 10.0), (3, 4, 2.0, 12.0),
            (4, 5, 2.0, 10.0), (5, 6, 2.0, 12.0), (6, 7, 2.0, 10.0), (7, 0, 2.0, 12.0),
            (1, 5, 3.0, 8.0),  (2, 6, 3.0, 8.0),  (0, 4, 4.0, 15.0), (3, 7, 4.0, 15.0)
        ]
        for u, v, lat, cap in edges:
            topo.add_link(u, v, capacity=cap, latency=lat)
        return topo

    @classmethod
    def create_bottleneck_diamond(cls) -> "NetworkTopology":
        """
        6-node Bottleneck Diamond with central capacity bottleneck (Source A).
        """
        topo = cls(name="Bottleneck Diamond (6 Nodes)")
        coords = {
            0: (-2.0, 1.0), 1: (-2.0, -1.0), 2: (-0.7, 0.0),
            3: (0.7, 0.0), 4: (2.0, 1.0), 5: (2.0, -1.0)
        }
        for nid, pos in coords.items():
            topo.add_node(nid, name=f"R{nid}", pos=pos)

        links = [
            (0, 2, 50.0, 5.0), (1, 2, 50.0, 5.0), (2, 3, 50.0, 8.0),
            (3, 4, 50.0, 5.0), (3, 5, 50.0, 5.0), (0, 1, 40.0, 4.0),
            (4, 5, 40.0, 4.0), (0, 4, 35.0, 20.0), (1, 5, 35.0, 20.0)
        ]
        for u, v, cap, lat in links:
            topo.add_link(u, v, capacity=cap, latency=lat)
        return topo

    @classmethod
    def create_nsfnet(cls) -> "NetworkTopology":
        """NSFNet (14 Nodes, 21 Links) cross-continental US topology."""
        topo = cls(name="NSFNet (14 Nodes, 21 Links)")
        coords = {
            0: (-2.4, 1.2), 1: (-2.2, 0.4), 2: (-1.8, -0.6), 3: (-1.1, 0.2),
            4: (-0.5, -0.4), 5: (-0.1, -1.1), 6: (0.1, 0.9), 7: (0.3, 0.1),
            8: (0.9, -0.8), 9: (1.5, 0.8), 10: (2.2, 1.3), 11: (2.1, 0.6),
            12: (1.9, 0.1), 13: (0.8, -1.3)
        }
        for nid, pos in coords.items():
            topo.add_node(nid, name=f"R{nid}", pos=pos)

        links = [
            (0, 1, 60.0, 12.0), (0, 2, 60.0, 18.0), (0, 3, 60.0, 14.0),
            (1, 2, 80.0, 8.0),  (1, 7, 50.0, 32.0), (2, 5, 50.0, 22.0),
            (3, 4, 60.0, 9.0),  (3, 10, 50.0, 35.0), (4, 5, 60.0, 15.0),
            (4, 6, 60.0, 14.0), (5, 8, 70.0, 12.0), (6, 7, 70.0, 6.0),
            (6, 9, 70.0, 8.0),  (7, 8, 60.0, 11.0), (8, 12, 60.0, 10.0),
            (8, 13, 60.0, 9.0), (9, 10, 60.0, 9.0), (9, 11, 80.0, 7.0),
            (10, 11, 80.0, 5.0), (11, 12, 80.0, 4.0), (12, 13, 60.0, 13.0)
        ]
        for u, v, cap, lat in links:
            topo.add_link(u, v, capacity=cap, latency=lat)
        return topo

    @classmethod
    def create_ring_mesh(cls) -> "NetworkTopology":
        """8-Node Ring-Mesh."""
        return cls.create_8node_mesh()

    @classmethod
    def create_grid_3x3(cls) -> "NetworkTopology":
        """9-Node 3x3 Grid."""
        topo = cls(name="Grid 3x3 (9 Nodes)")
        for r in range(3):
            for c in range(3):
                nid = r * 3 + c
                topo.add_node(nid, name=f"R{nid}", pos=(c * 1.5 - 1.5, 1.5 - r * 1.5))
        for r in range(3):
            for c in range(2):
                topo.add_link(r * 3 + c, r * 3 + c + 1, capacity=50.0, latency=5.0)
        for r in range(2):
            for c in range(3):
                topo.add_link(r * 3 + c, (r + 1) * 3 + c, capacity=50.0, latency=5.0)
        return topo

    @classmethod
    def create_congestion_mesh_6(cls) -> "NetworkTopology":
        """
        6-Node Weighted Congestion Mesh (A-F) modeling latency * (1 + congestion) link weights.
        """
        topo = cls(name="6-Node Congestion Mesh (A-F)")
        labels = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F"}
        coords = {
            0: (-2.0, 0.0), 1: (-0.8, 1.1), 2: (-0.8, -1.1),
            3: (0.8, 1.1),  4: (0.8, -1.1), 5: (2.0, 0.0),
        }
        for nid, lbl in labels.items():
            topo.add_node(nid, name=lbl, pos=coords[nid])

        # (u, v, base_latency_ms, congestion_factor, capacity_units)
        edges = [
            (0, 1, 8.0, 0.15, 14.0), (0, 2, 5.0, 0.35, 12.0),
            (1, 2, 2.0, 0.10, 14.0), (1, 3, 7.0, 0.25, 12.0),
            (2, 3, 4.0, 0.20, 12.0), (2, 4, 8.0, 0.12, 16.0),
            (3, 4, 3.0, 0.30, 12.0), (3, 5, 6.0, 0.18, 14.0),
            (4, 5, 2.0, 0.08, 16.0), (1, 4, 9.0, 0.22, 14.0),
        ]
        for u, v, lat, cong, cap in edges:
            topo.add_link(u, v, capacity=cap, latency=lat, telemetry_weight=1.0 + cong)
        return topo


# Re-export candidate_paths for Source B compatibility
from quantumflow.candidate_paths import candidate_paths, extract_candidate_paths

__all__ = [
    "edge_key",
    "path_edges",
    "Node",
    "Link",
    "NetworkTopology",
    "make_topology",
    "create_topology_by_name",
    "load_json_scenario",
    "build_scenario",
    "candidate_paths",
    "extract_candidate_paths",
]
# -----------------------------------------------------------------------------
# Source B Compatibility & Real Backbone Scenario Functions
# -----------------------------------------------------------------------------
def make_topology() -> nx.Graph:
    """Returns NetworkX Graph of the 8-router mesh topology (Source B compatible)."""
    return NetworkTopology.create_8node_mesh().to_networkx(active_only=True)


def create_topology_by_name(topology_name: str) -> NetworkTopology:
    """Instantiate any supported network topology by name."""
    key = topology_name.lower().strip()
    if any(t in key for t in ("congestion", "6-node", "a-f")):
        return NetworkTopology.create_congestion_mesh_6()
    if any(t in key for t in ("nsfnet", "nsf")):
        return NetworkTopology.create_nsfnet()
    if any(t in key for t in ("diamond", "bottleneck")):
        return NetworkTopology.create_bottleneck_diamond()
    if any(t in key for t in ("grid", "3x3")):
        return NetworkTopology.create_grid_3x3()
    if "ring" in key:
        return NetworkTopology.create_ring_mesh()
    return NetworkTopology.create_8node_mesh()


def load_json_scenario(scenario_id: str) -> Dict[str, Any]:
    """Load a curated real-world scenario from data/scenarios.json."""
    import json
    import os
    json_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "data", "scenarios.json")
    )
    with open(json_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    entry = next((s for s in payload.get("scenarios", []) if s["id"] == scenario_id), None)
    if entry is None:
        raise ValueError(f"Scenario ID '{scenario_id}' not found in data/scenarios.json")

    topo = create_topology_by_name(entry["topology"])
    G = topo.to_networkx(active_only=True)
    flows = [(int(f["source"]), int(f["destination"]), float(f["demand"])) for f in entry["flows"]]
    return dict(G=G, flows=flows, failed=[], name=scenario_id, topology=topo)


def build_scenario(
    name: str,
    seed: int = 0,
    n_flows: int = 4,
    surge: float = 1.5,
    topology_name: str = "mesh_8"
) -> Dict[str, Any]:
    """
    Build automated scenario dict(G, flows, failed, name, topology, rep) with realistic contention
    and deterministic failure injection.
    Supports: 'normal' | 'surge' | 'failure' | 'multi_failure' or JSON IDs ('scenario_normal', ...).
    Keeps network connected and routable.
    """
    if name in ("scenario_normal", "scenario_surge", "scenario_nsfnet"):
        return load_json_scenario(name)

    if name not in ("normal", "surge", "failure", "multi_failure"):
        raise ValueError(f"Unknown scenario '{name}'")

    rep = ExperimentReproducibility(master_seed=seed)
    topo = create_topology_by_name(topology_name)
    G = topo.to_networkx(active_only=True)

    # Generate realistic competing traffic flows matching selected topology
    from quantumflow.traffic_generator import make_flows, generate_traffic_flows
    if "8-router" in topo.name.lower() or "ring" in topo.name.lower():
        flows = make_flows(G, n=n_flows, seed=seed)
    else:
        preset = "high_contention" if name == "surge" else "default"
        structured = generate_traffic_flows(topo, preset=preset, num_flows=n_flows, seed=seed)
        flows = [f.to_tuple() for f in structured[:n_flows]]

    if name == "surge" and ("8-router" in topo.name.lower() or "ring" in topo.name.lower()):
        flows = [(s, t, d * surge) for s, t, d in flows]

    failed = []
    if name in ("failure", "multi_failure"):
        weight_key = "lat" if any("lat" in d for _, _, d in G.edges(data=True)) else "latency"
        load = {edge_key(*e): 0.0 for e in G.edges}
        for s, t, d in flows:
            for e in path_edges(nx.shortest_path(G, s, t, weight=weight_key)):
                load[e] += d

        want = 1 if name == "failure" else 2
        for e in sorted(load, key=lambda edge: -load[edge]):
            if len(failed) == want or load[e] == 0:
                break
            H = G.copy()
            H.remove_edges_from(failed + [e])
            if nx.is_connected(H):
                failed.append(e)

        G.remove_edges_from(failed)
        for u, v in failed:
            topo.inject_link_failure(u, v)

    return dict(G=G, flows=flows, failed=failed, name=name, topology=topo, rep=rep)
