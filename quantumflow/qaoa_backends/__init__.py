"""
QAOA Backends Module Initialization and Factory.
CIT – IBM Qiskit Fall Fest 2026
"""

from typing import Dict, Any, Optional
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


def run_qaoa(
    qubo: Any,
    reps: int = 3,
    seed: int = 0,
    maxiter: int = 150,
    restarts: int = 3,
    shots: int = 2048,
    backend: str = "ansatz",
    optimizer: str = "COBYLA"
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
        optimizer=optimizer
    )


__all__ = [
    "BaseQAOABackend",
    "QAOAResult",
    "linear_ramp_schedule",
    "CustomQAOABackend",
    "QiskitAnsatzBackend",
    "get_qaoa_backend",
    "run_qaoa",
]
