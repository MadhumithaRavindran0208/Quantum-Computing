"""
Unit Tests for Traffic Generation, Flow Matrix Presets, and Surge Scenarios.
"""

import pytest
from quantumflow.network_model import NetworkTopology
from quantumflow.traffic_generator import (
    TrafficFlow,
    generate_traffic_flows,
    inject_flow_demand_spike,
)


def test_traffic_flow_dataclass_initialization():
    flow = TrafficFlow(flow_id=42, source=1, destination=7, demand=35.5)
    assert flow.flow_id == 42
    assert flow.source == 1
    assert flow.destination == 7
    assert flow.demand == 35.5
    assert "R1->R7" in flow.name
    assert flow.priority == 1


def test_diamond_topology_presets():
    topo = NetworkTopology.create_bottleneck_diamond()

    # Normal preset
    flows_normal = generate_traffic_flows(topo, preset="default")
    assert len(flows_normal) == 2
    assert flows_normal[0].source == 0 and flows_normal[0].destination == 4
    assert flows_normal[1].source == 1 and flows_normal[1].destination == 5

    # High contention / surge preset
    flows_surge = generate_traffic_flows(topo, preset="high_contention")
    assert len(flows_surge) == 2
    # Demands should exceed normal demands
    assert flows_surge[0].demand > flows_normal[0].demand
    assert flows_surge[1].demand > flows_normal[1].demand


def test_nsfnet_and_ring_presets():
    nsf = NetworkTopology.create_nsfnet()
    flows_nsf = generate_traffic_flows(nsf, preset="default")
    assert len(flows_nsf) == 4
    for f in flows_nsf:
        assert f.source in nsf.nodes
        assert f.destination in nsf.nodes
        assert f.demand > 0.0

    ring = NetworkTopology.create_ring_mesh()
    flows_ring = generate_traffic_flows(ring, preset="default")
    assert len(flows_ring) == 3


def test_random_traffic_generation_reproducibility():
    topo = NetworkTopology.create_grid_3x3()

    flows_a = generate_traffic_flows(topo, preset="random", num_flows=4, min_demand=10.0, max_demand=25.0, seed=123)
    flows_b = generate_traffic_flows(topo, preset="random", num_flows=4, min_demand=10.0, max_demand=25.0, seed=123)

    assert len(flows_a) == 4
    for f_a, f_b in zip(flows_a, flows_b):
        assert f_a.source == f_b.source
        assert f_a.destination == f_b.destination
        assert f_a.demand == f_b.demand


def test_inject_flow_demand_spike():
    topo = NetworkTopology.create_bottleneck_diamond()
    flows = generate_traffic_flows(topo, preset="default")
    orig_demand_0 = flows[0].demand
    orig_demand_1 = flows[1].demand

    # Inject 1.5x spike on Flow 0
    spiked_flows = inject_flow_demand_spike(flows, flow_id=0, multiplier=1.5)

    assert len(spiked_flows) == len(flows)
    assert spiked_flows[0].demand == round(orig_demand_0 * 1.5, 1)
    # Flow 1 demand should remain unchanged
    assert spiked_flows[1].demand == orig_demand_1
    assert "[SURGE" in spiked_flows[0].name or "[SPIKE" in spiked_flows[0].name
