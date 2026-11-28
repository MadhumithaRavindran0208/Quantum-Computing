"""
Unit Tests for Evaluator and Scientific Metrics.
CIT – IBM Qiskit Fall Fest 2026
"""

import pytest
import numpy as np
from quantumflow.network_model import NetworkTopology, build_scenario, candidate_paths
from quantumflow.traffic_generator import TrafficFlow
from quantumflow.candidate_paths import extract_candidate_paths
from quantumflow.qubo_builder import build_qubo
from quantumflow.evaluator import evaluate, RoutingEvaluator


def test_evaluate_function_metrics():
    sc = build_scenario("normal", seed=0, n_flows=3)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    # Use first candidate path for each flow
    sample_plan = [ps[f][0] for f in range(len(ps))]
    m = evaluate(sc["G"], sc["flows"], sample_plan, qubo.lnorm)

    assert "avg_latency" in m
    assert "worst_latency" in m
    assert "max_util" in m
    assert "mean_util" in m
    assert "util_variance" in m
    assert "overloaded_links" in m
    assert "feasible" in m
    assert "total_cost" in m

    assert m["avg_latency"] > 0.0
    assert m["worst_latency"] >= m["avg_latency"]
    assert m["max_util"] >= 0.0
    assert m["total_cost"] > 0.0


def test_routing_evaluator_class_wrapper():
    topo = NetworkTopology.create_bottleneck_diamond()
    flows = [
        TrafficFlow(flow_id=0, source=0, destination=4, demand=28.0),
        TrafficFlow(flow_id=1, source=1, destination=5, demand=28.0),
    ]
    candidates = extract_candidate_paths(topo, flows, k=2)
    routes = {0: candidates[0][0], 1: candidates[1][0]}

    evaluator = RoutingEvaluator()
    m = evaluator.evaluate("Dijkstra", topo, flows, routes, execution_time=0.01)

    assert m.avg_latency > 0.0
    assert m.algorithm_name == "Dijkstra"
    assert m.total_cost > 0.0
    assert m.time_s == 0.01
