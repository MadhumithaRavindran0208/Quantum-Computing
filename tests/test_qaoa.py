"""
Unit Tests for QAOA Solver and Variational Circuit Execution.
"""

import pytest
from quantumflow.network_model import NetworkTopology
from quantumflow.traffic_generator import TrafficFlow
from quantumflow.candidate_paths import extract_candidate_paths
from quantumflow.qubo_builder import QUBOBuilder
from quantumflow.qaoa_solver import QAOASolver


def test_qaoa_execution():
    topo = NetworkTopology.create_bottleneck_diamond()
    flows = [
        TrafficFlow(flow_id=0, source=0, destination=4, demand=25.0),
        TrafficFlow(flow_id=1, source=1, destination=5, demand=25.0),
    ]
    candidates = extract_candidate_paths(topo, flows, k=2)

    builder = QUBOBuilder(topo, flows, candidates, lambda_single_path=120.0, lambda_congestion=80.0)
    solver = QAOASolver(reps=1, optimizer="COBYLA", max_iter=25, random_seed=42)
    result = solver.solve(builder)

    assert result.num_qubits == 4
    assert result.reps == 1
    assert len(result.energy_history) > 0
    # Final energy should be less than or equal to initial energy
    assert result.energy_history[-1] <= result.energy_history[0] + 1e-3
    assert len(result.decoded_routes) == 2
    assert result.circuit is not None
