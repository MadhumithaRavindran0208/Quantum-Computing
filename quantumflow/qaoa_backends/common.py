"""
Common Data Structures and Abstract Base Class for QAOA Backends.
CIT – IBM Qiskit Fall Fest 2026
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
from abc import ABC, abstractmethod
import numpy as np
from qiskit import QuantumCircuit
from quantumflow.qubo_builder import Qubo


def linear_ramp_schedule(reps: int, dt: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute adiabatic linear-ramp QAOA initial parameters (gamma, beta) for depth p=reps.

    Schedule:
        gamma_l = ((l + 0.5) / p) * dt
        beta_l  = -(1 - (l + 0.5) / p) * dt
    Uses opposite signs because |+>^N is the ground state of -Sum_i X_i while
    QAOA cost/mixer unitaries execute exp(-i * gamma * H_C) and exp(-i * beta * Sum X_i).
    """
    l_vals = np.arange(max(1, int(reps)), dtype=float)
    gammas = ((l_vals + 0.5) / float(reps)) * dt
    betas = -(1.0 - (l_vals + 0.5) / float(reps)) * dt
    return gammas, betas


@dataclass
class QAOAResult:
    """Unified result structure produced by all QAOA backends."""
    backend_name: str
    num_qubits: int
    reps: int
    optimal_gamma: List[float]
    optimal_beta: List[float]
    expected_energy: float
    best_energy: float
    history: List[float]
    nfev: int
    circuit_depth: int
    gate_counts: Dict[str, int]
    two_qubit_gate_count: int
    execution_time_s: float
    chosen_int: Optional[int]
    chosen_bitstring: Optional[str]
    decoded_paths: Optional[List[List[int]]]
    is_strictly_feasible: bool
    valid_sample_frac: float
    p_ground: float
    energy_gap: float
    seed: int
    probabilities: np.ndarray
    all_energies: Optional[np.ndarray] = None
    circuit: Optional[QuantumCircuit] = None
    optimal_theta: Optional[List[float]] = None

    @property
    def energy_history(self) -> List[float]:
        return self.history

    @property
    def decoded_routes(self) -> Optional[List[List[int]]]:
        return self.decoded_paths

    def to_dict(self) -> Dict[str, Any]:
        """Convert scalar metrics to dictionary for logging and serialization."""
        return {
            "backend": self.backend_name,
            "n_qubits": self.num_qubits,
            "reps": self.reps,
            "expected_energy": self.expected_energy,
            "best_energy": self.best_energy,
            "nfev": self.nfev,
            "circuit_depth": self.circuit_depth,
            "two_qubit_gate_count": self.two_qubit_gate_count,
            "time_s": self.execution_time_s,
            "chosen_bitstring": self.chosen_bitstring,
            "feasible": self.is_strictly_feasible,
            "valid_sample_frac": self.valid_sample_frac,
            "p_ground": self.p_ground,
            "energy_gap": self.energy_gap,
            "seed": self.seed
        }


class BaseQAOABackend(ABC):
    """Abstract base class for QAOA optimization backends."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def solve(
        self,
        qubo: Qubo,
        reps: int = 2,
        seed: int = 0,
        maxiter: int = 150,
        restarts: int = 1,
        shots: int = 2048,
        optimizer: str = "COBYLA"
    ) -> QAOAResult:
        """Execute QAOA optimization and return unified QAOAResult."""
        pass
