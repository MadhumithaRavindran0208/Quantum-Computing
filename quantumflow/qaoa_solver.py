"""
Backwards-Compatibility Wrapper for QAOASolver.
CIT – IBM Qiskit Fall Fest 2026
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from quantumflow.qubo_builder import Qubo, QUBOBuilder
from quantumflow.qaoa_backends import CustomQAOABackend, QAOAResult, get_qaoa_backend


class QAOASolver:
    """
    Backwards-compatible interface preserving Source A's QAOASolver API
    backed by the unified CustomQAOABackend.
    """

    def __init__(
        self,
        reps: int = 1,
        optimizer: str = "COBYLA",
        max_iter: int = 60,
        initial_params: Optional[np.ndarray] = None,
        random_seed: Optional[int] = 42,
    ):
        self.reps = reps
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.initial_params = initial_params
        self.random_seed = random_seed
        self._backend = CustomQAOABackend()

    def solve(self, builder_or_qubo: Any) -> QAOAResult:
        qubo = builder_or_qubo.qubo if hasattr(builder_or_qubo, "qubo") else builder_or_qubo
        return self._backend.solve(
            qubo=qubo,
            reps=self.reps,
            seed=self.random_seed if self.random_seed is not None else 0,
            maxiter=self.max_iter,
            restarts=1,
            optimizer=self.optimizer
        )


__all__ = ["QAOASolver", "QAOAResult"]
