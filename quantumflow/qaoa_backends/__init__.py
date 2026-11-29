"""
QAOA Backends Module Initialization and Factory.
CIT – IBM Qiskit Fall Fest 2026
"""

from typing import Dict, Any, Optional, Sequence
from qiskit import QuantumCircuit
from .common import BaseQAOABackend, QAOAResult, linear_ramp_schedule
from .custom_qaoa import CustomQAOABackend
from .qiskit_ansatz import QiskitAnsatzBackend


def get_qaoa_backend(name: str = "ansatz") -> BaseQAOABackend:
    """
    Factory function returning the selected QAOA backend.
    
    Args:
        name: 'ansatz' | 'qiskit_ansatz' for Backend B (Qiskit QAOAAnsatz).
              'custom' | 'custom_qaoa' for Backend A (Custom Parameterized Circuit).
    """
    clean_name = name.lower().strip()
    if clean_name in ("custom", "custom_qaoa", "parameterized"):
        return CustomQAOABackend()
    elif clean_name in ("ansatz", "qiskit_ansatz", "qiskit"):
        return QiskitAnsatzBackend()
    else:
        raise ValueError(f"Unknown QAOA backend '{name}'. Supported: 'ansatz', 'custom'.")


def build_bound_circuit(
    qubo: Any,
    reps: int = 3,
    backend: str = "ansatz",
    optimal_theta: Optional[Sequence[float]] = None,
    optimal_gamma: Optional[Sequence[float]] = None,
    optimal_beta: Optional[Sequence[float]] = None,
    measure: bool = False,
) -> QuantumCircuit:
    """Build a parameter-bound QAOA circuit on the requested backend without running an optimizer."""
    b = get_qaoa_backend(backend)
    return b.build_bound_circuit(
        qubo=qubo,
        reps=reps,
        optimal_theta=optimal_theta,
        optimal_gamma=optimal_gamma,
        optimal_beta=optimal_beta,
        measure=measure,
    )


def run_qaoa(
    qubo: Any,
    reps: int = 3,
    seed: int = 0,
    maxiter: int = 150,
    restarts: int = 3,
    shots: int = 2048,
    backend: str = "ansatz",
    optimizer: str = "COBYLA",
    optimal_theta: Optional[Sequence[float]] = None,
    optimal_gamma: Optional[Sequence[float]] = None,
    optimal_beta: Optional[Sequence[float]] = None,
) -> QAOAResult:
    """Convenience functional wrapper compatible with both Source A and Source B."""
    b = get_qaoa_backend(backend)
    return b.solve(
        qubo=qubo,
        reps=reps,
        seed=seed,
        maxiter=maxiter,
        restarts=restarts,
        shots=shots,
        optimizer=optimizer,
        optimal_theta=optimal_theta,
        optimal_gamma=optimal_gamma,
        optimal_beta=optimal_beta,
    )


__all__ = [
    "BaseQAOABackend",
    "QAOAResult",
    "linear_ramp_schedule",
    "CustomQAOABackend",
    "QiskitAnsatzBackend",
    "get_qaoa_backend",
    "build_bound_circuit",
    "run_qaoa",
]
