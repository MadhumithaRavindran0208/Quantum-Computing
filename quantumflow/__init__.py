"""
QuantumFlow: Hybrid Quantum-Classical Network Optimization Engine
CIT – IBM Qiskit Fall Fest 2026

Unified platform combining advanced network modeling, reproducible QUBO formulation,
dual QAOA backends (Custom Parameterized + Qiskit qaoa_ansatz), classical baselines,
exact brute-force ground-truth validation, cloud QPU submission, and interactive analytics.
"""

__version__ = "2.0.0"
__author__ = "QuantumFlow Research Engineering Team"

from quantumflow.reproducibility import ExperimentReproducibility, create_reproducible_suite
from quantumflow.network_model import (
    NetworkTopology, Node, Link, edge_key, path_edges,
    make_topology, build_scenario
)
from quantumflow.traffic_generator import (
    TrafficFlow, make_flows, generate_traffic_flows, inject_flow_demand_spike
)
from quantumflow.candidate_paths import PathCandidate, extract_candidate_paths
from quantumflow.qubo_builder import (
    Qubo, QUBOBuilder, build_qubo, energies, decode,
    DEFAULT_LAM1, DEFAULT_LAM2, DEFAULT_MU, MAX_QUBITS
)
from quantumflow.ising import (
    to_ising, to_ising_algebraic, to_ising_qiskit_opt, verify_qubo_ising_equivalence
)
from quantumflow.qaoa_backends import (
    QAOAResult, CustomQAOABackend, QiskitAnsatzBackend, get_qaoa_backend, run_qaoa
)
from quantumflow.qaoa import run_qaoa_ibm, run_qaoa_qbraid
from quantumflow.simulation import sample_measurement_shots, SamplingResult
from quantumflow.baselines import (
    dijkstra, greedy, milp_solver, brute_force_qubo,
    DijkstraRouter, CongestionAwareRouter, MILPRouter, BaselineResult
)
from quantumflow.evaluator import (
    evaluate, RoutingEvaluator, SolutionMetrics, BenchmarkResult, build_benchmark_result,
    compare_simulator_vs_hardware, compute_hop_counts,
)
from quantumflow.benchmark import run_instance, SOLVERS
from quantumflow.hardware_interface import QuantumExecutionManager, ExecutionMode, DualStageResult

__all__ = [
    "ExperimentReproducibility",
    "create_reproducible_suite",
    "NetworkTopology",
    "Node",
    "Link",
    "edge_key",
    "path_edges",
    "make_topology",
    "build_scenario",
    "TrafficFlow",
    "make_flows",
    "generate_traffic_flows",
    "inject_flow_demand_spike",
    "PathCandidate",
    "extract_candidate_paths",
    "Qubo",
    "QUBOBuilder",
    "build_qubo",
    "energies",
    "decode",
    "to_ising",
    "to_ising_algebraic",
    "to_ising_qiskit_opt",
    "verify_qubo_ising_equivalence",
    "QAOAResult",
    "CustomQAOABackend",
    "QiskitAnsatzBackend",
    "get_qaoa_backend",
    "run_qaoa",
    "run_qaoa_ibm",
    "run_qaoa_qbraid",
    "sample_measurement_shots",
    "SamplingResult",
    "dijkstra",
    "greedy",
    "milp_solver",
    "brute_force_qubo",
    "DijkstraRouter",
    "CongestionAwareRouter",
    "MILPRouter",
    "BaselineResult",
    "evaluate",
    "RoutingEvaluator",
    "SolutionMetrics",
    "BenchmarkResult",
    "build_benchmark_result",
    "compare_simulator_vs_hardware",
    "compute_hop_counts",
    "run_instance",
    "SOLVERS",
    "QuantumExecutionManager",
    "ExecutionMode",
    "DualStageResult",
]
