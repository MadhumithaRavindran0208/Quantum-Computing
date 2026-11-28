"""
Unit Tests for Network Topology and Failure Injection.
"""

import pytest
from quantumflow.network_model import NetworkTopology, Link


def test_bottleneck_diamond_creation():
    topo = NetworkTopology.create_bottleneck_diamond()
    assert len(topo.nodes) == 6
    assert len(topo.links) == 9
    assert topo.get_link(2, 3) is not None
    assert topo.get_link(2, 3).capacity == 50.0


def test_link_failure_and_restoration():
    topo = NetworkTopology.create_bottleneck_diamond()
    link = topo.get_link(2, 3)
    assert link.active is True

    # Inject failure
    success = topo.inject_link_failure(2, 3)
    assert success is True
    assert link.active is False

    # Check NetworkX graph excludes severed link
    G = topo.to_networkx(active_only=True)
    assert not G.has_edge(2, 3)

    # Restore link
    restored = topo.restore_link(2, 3)
    assert restored is True
    assert link.active is True
    G_restored = topo.to_networkx(active_only=True)
    assert G_restored.has_edge(2, 3)


def test_load_calculation():
    topo = NetworkTopology.create_bottleneck_diamond()
    flow_assignments = {0: [0, 2, 3, 4], 1: [1, 2, 3, 5]}
    flow_demands = {0: 20.0, 1: 15.0}
    topo.apply_flow_routing(flow_assignments, flow_demands)

    central_link = topo.get_link(2, 3)
    assert central_link.load == 35.0
    assert abs(central_link.utilization - (35.0 / 50.0)) < 1e-5
