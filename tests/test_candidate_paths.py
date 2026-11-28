"""
Unit Tests for Candidate Path Generation and Topology Path Routing.
"""

import pytest
from quantumflow.network_model import NetworkTopology
from quantumflow.traffic_generator import TrafficFlow
from quantumflow.candidate_paths import extract_candidate_paths, PathCandidate


def test_candidate_paths_extraction_k_limit():
    topo = NetworkTopology.create_bottleneck_diamond()
    flows = [
        TrafficFlow(flow_id=0, source=0, destination=4, demand=20.0),
        TrafficFlow(flow_id=1, source=1, destination=5, demand=20.0),
    ]

    # Test with k=1
    cands_k1 = extract_candidate_paths(topo, flows, k=1)
    assert len(cands_k1[0]) == 1
    assert len(cands_k1[1]) == 1

    # Test with k=2
    cands_k2 = extract_candidate_paths(topo, flows, k=2)
    assert len(cands_k2[0]) == 2
    assert len(cands_k2[1]) == 2

    # Verify first candidate is strictly the shortest latency path
    for fid in [0, 1]:
        assert cands_k2[fid][0].total_latency <= cands_k2[fid][1].total_latency


def test_candidate_path_properties_and_loop_free():
    topo = NetworkTopology.create_bottleneck_diamond()
    flows = [
        TrafficFlow(flow_id=0, source=0, destination=4, demand=25.0),
    ]
    cands = extract_candidate_paths(topo, flows, k=3)[0]

    for cand in cands:
        # 1. Loop-free check: no duplicate nodes
        assert len(cand.nodes) == len(set(cand.nodes)), f"Path {cand.nodes} contains loops!"
        assert cand.nodes[0] == 0
        assert cand.nodes[-1] == 4

        # 2. Edge count equals hop count
        assert len(cand.edges) == len(cand.nodes) - 1
        assert cand.hop_count == len(cand.edges)

        # 3. Verify total latency matches sum of edge latencies
        calc_lat = 0.0
        min_cap = float("inf")
        for u, v in cand.edges:
            link = topo.get_link(u, v)
            assert link is not None
            calc_lat += link.latency
            min_cap = min(min_cap, link.capacity)

        assert abs(cand.total_latency - calc_lat) < 1e-4
        assert abs(cand.bottleneck_capacity - min_cap) < 1e-4


def test_candidate_paths_prune_failed_links():
    topo = NetworkTopology.create_bottleneck_diamond()
    flows = [
        TrafficFlow(flow_id=0, source=0, destination=4, demand=20.0),
    ]

    # Pre-failure candidates
    cands_pre = extract_candidate_paths(topo, flows, k=2)[0]
    # Path 0: [0, 2, 3, 4], Path 1: [0, 4]
    assert any((2, 3) in c.edges for c in cands_pre)

    # Sever central link (2, 3)
    topo.inject_link_failure(2, 3)

    # Post-failure candidates must NOT traverse severed link (2, 3)
    cands_post = extract_candidate_paths(topo, flows, k=2)[0]
    assert len(cands_post) > 0
    for cand in cands_post:
        assert (2, 3) not in cand.edges, f"Path {cand.nodes} traverses severed link (2, 3)!"


def test_candidate_paths_disconnected_graph():
    topo = NetworkTopology(name="Disconnected Network")
    topo.add_node(0, "R0")
    topo.add_node(1, "R1")
    # No link between 0 and 1
    flows = [TrafficFlow(flow_id=0, source=0, destination=1, demand=10.0)]
    cands = extract_candidate_paths(topo, flows, k=2)
    assert len(cands[0]) == 0
