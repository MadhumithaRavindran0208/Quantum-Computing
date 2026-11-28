"""
Public Facade (Stage 1 Classical): Topology, Flows, Failure Injection, and Candidate Paths.
CIT – IBM Qiskit Fall Fest 2026

Delegates directly to the unified core engines (`network_model`, `traffic_generator`,
and `candidate_paths`) so all entrypoints (`run_ibm.py`, `run_qbraid.py`,
`QuantumFlow_Demo.ipynb`, `run_benchmark.py`, and `app.py`) share identical seeded behavior.
"""

from quantumflow.network_model import (
    edge_key,
    path_edges,
    make_topology,
    create_topology_by_name,
    load_json_scenario,
    build_scenario,
)
from quantumflow.traffic_generator import make_flows
from quantumflow.candidate_paths import candidate_paths

__all__ = [
    "edge_key",
    "path_edges",
    "make_topology",
    "create_topology_by_name",
    "load_json_scenario",
    "make_flows",
    "candidate_paths",
    "build_scenario",
]
