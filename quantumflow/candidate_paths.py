"""
Unified Candidate Path Generation for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Extracts k loop-free candidate paths per traffic flow, ensuring no loops,
pruning severed links, and calculating hop counts, propagation latency, and bottleneck capacity.
Supports both Source B list-of-lists and Source A PathCandidate structures.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Any, Union
import itertools
import networkx as nx
from quantumflow.network_model import NetworkTopology, edge_key, path_edges


@dataclass
class PathCandidate:
    """
    Represents one candidate routing path for a specific traffic flow.
    
    Attributes:
        path_id: Index of path among candidates for this flow (0, 1, ..., k-1).
        flow_id: Flow identifier this path belongs to.
        nodes: Sequence of node IDs from source to destination.
        edges: List of canonical undirected edge tuples (u, v) traversed.
        total_latency: Aggregate base propagation latency along the path (ms).
        bottleneck_capacity: Minimum link bandwidth capacity along the path.
    """
    path_id: int
    flow_id: int
    nodes: List[int]
    edges: List[Tuple[int, int]]
    total_latency: float
    bottleneck_capacity: float

    @property
    def hop_count(self) -> int:
        return len(self.edges)

    def __repr__(self) -> str:
        path_str = "->".join(str(n) for n in self.nodes)
        return f"PathCandidate(f={self.flow_id}, p={self.path_id}, [{path_str}], lat={self.total_latency:.1f}ms)"


def candidate_paths(
    G: nx.Graph,
    flows: List[Union[Tuple[int, int, float], Any]],
    k: int
) -> List[List[List[int]]]:
    """
    Extract up to k loop-free lowest-latency paths per flow (Source B compatible).
    Returns list of candidate path node-lists for each flow: paths[flow_idx][path_idx].
    """
    paths_out = []
    weight_attr = "lat" if any("lat" in d for _, _, d in G.edges(data=True)) else "latency"
    if not any(weight_attr in d for _, _, d in G.edges(data=True)):
        weight_attr = "weight"

    for item in flows:
        if isinstance(item, tuple):
            s, t = item[0], item[1]
        elif hasattr(item, "source") and hasattr(item, "destination"):
            s, t = item.source, item.destination
        else:
            s, t = item[0], item[1]

        if s in G and t in G and nx.has_path(G, s, t):
            try:
                gen = nx.shortest_simple_paths(G, s, t, weight=weight_attr)
                cand_list = list(itertools.islice(gen, k))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                cand_list = []
        else:
            cand_list = []
        paths_out.append(cand_list)

    return paths_out


def extract_candidate_paths(
    topology: Union[NetworkTopology, nx.Graph],
    flows: List[Any],
    k: int = 2
) -> Dict[int, List[PathCandidate]]:
    """
    Extract up to k candidate paths mapped to PathCandidate objects (Source A compatible).
    Returns Dict[flow_id -> List[PathCandidate]].
    """
    if isinstance(topology, NetworkTopology):
        G = topology.to_networkx(active_only=True)
    else:
        G = topology

    raw_paths = candidate_paths(G, flows, k)
    dict_out: Dict[int, List[PathCandidate]] = {}

    for f_idx, path_list in enumerate(raw_paths):
        flow_id = flows[f_idx].flow_id if hasattr(flows[f_idx], "flow_id") else f_idx
        cands: List[PathCandidate] = []
        for p_idx, node_path in enumerate(path_list):
            edges = path_edges(node_path)
            tot_lat = 0.0
            min_cap = float("inf")
            for u, v in edges:
                edge_data = G.get_edge_data(u, v) or {}
                tot_lat += float(edge_data.get("lat", edge_data.get("latency", 5.0)))
                min_cap = min(min_cap, float(edge_data.get("cap", edge_data.get("capacity", 50.0))))

            cands.append(PathCandidate(
                path_id=p_idx,
                flow_id=flow_id,
                nodes=node_path,
                edges=edges,
                total_latency=tot_lat,
                bottleneck_capacity=min_cap if min_cap != float("inf") else 0.0
            ))
        dict_out[flow_id] = cands

    return dict_out
