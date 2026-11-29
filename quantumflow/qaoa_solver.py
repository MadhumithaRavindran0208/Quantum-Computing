"""
Backwards-Compatibility Wrapper for QAOASolver.
CIT – IBM Qiskit Fall Fest 2026
"""

import json
from typing import Dict, List, Tuple, Optional, Any, Sequence, Union
import numpy as np
from qiskit import QuantumCircuit
from quantumflow.qubo_builder import Qubo, QUBOBuilder
from quantumflow.qaoa_backends import CustomQAOABackend, QAOAResult, get_qaoa_backend


class QAOASolver:
    """
    Backwards-compatible interface preserving Source A's QAOASolver API
    backed by the unified CustomQAOABackend, with decoupled training/inference support.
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

    def solve(
        self,
        builder_or_qubo: Any,
        optimal_theta: Optional[Sequence[float]] = None,
        optimal_gamma: Optional[Sequence[float]] = None,
        optimal_beta: Optional[Sequence[float]] = None,
        shots: int = 2048,
    ) -> QAOAResult:
        qubo = builder_or_qubo.qubo if hasattr(builder_or_qubo, "qubo") else builder_or_qubo
        return self._backend.solve(
            qubo=qubo,
            reps=self.reps,
            seed=self.random_seed if self.random_seed is not None else 0,
            maxiter=self.max_iter,
            restarts=1,
            shots=shots,
            optimizer=self.optimizer,
            optimal_theta=optimal_theta,
            optimal_gamma=optimal_gamma,
            optimal_beta=optimal_beta,
        )

    def build_bound_circuit(
        self,
        builder_or_qubo: Any,
        params_or_result: Optional[Union[QAOAResult, Dict[str, Any]]] = None,
        optimal_theta: Optional[Sequence[float]] = None,
        optimal_gamma: Optional[Sequence[float]] = None,
        optimal_beta: Optional[Sequence[float]] = None,
        measure: bool = True,
    ) -> QuantumCircuit:
        """Bind pre-trained variational parameters onto a transpiled QAOA circuit."""
        qubo = builder_or_qubo.qubo if hasattr(builder_or_qubo, "qubo") else builder_or_qubo
        if params_or_result is not None:
            if isinstance(params_or_result, QAOAResult):
                optimal_theta = optimal_theta or params_or_result.optimal_theta
                optimal_gamma = optimal_gamma or params_or_result.optimal_gamma
                optimal_beta = optimal_beta or params_or_result.optimal_beta
            elif isinstance(params_or_result, dict):
                optimal_theta = optimal_theta or params_or_result.get("optimal_theta") or params_or_result.get("theta")
                optimal_gamma = optimal_gamma or params_or_result.get("optimal_gamma")
                optimal_beta = optimal_beta or params_or_result.get("optimal_beta")
        return self._backend.build_bound_circuit(
            qubo=qubo,
            reps=self.reps,
            optimal_theta=optimal_theta,
            optimal_gamma=optimal_gamma,
            optimal_beta=optimal_beta,
            measure=measure,
        )

    @staticmethod
    def export_parameters(
        result: Union[QAOAResult, Dict[str, Any]],
        filepath: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Export/serialize trained variational parameters to dict and optional JSON file."""
        if isinstance(result, QAOAResult):
            return result.export_parameters(filepath=filepath)
        theta = result.get("optimal_theta") or result.get("theta")
        reps = int(result.get("reps", len(theta) // 2 if theta is not None else 1))
        if theta is not None:
            theta_list = [float(x) for x in theta]
            betas = theta_list[:reps]
            gammas = theta_list[reps:]
        else:
            gammas = [float(x) for x in result.get("optimal_gamma", [])]
            betas = [float(x) for x in result.get("optimal_beta", [])]
            theta_list = betas + gammas
        payload = {
            "backend_name": str(result.get("backend_name", result.get("backend", "custom_qaoa"))),
            "reps": reps,
            "optimal_gamma": gammas,
            "optimal_beta": betas,
            "optimal_theta": theta_list,
            "expected_energy": float(result.get("expected_energy", result.get("expectation", 0.0))),
        }
        if filepath:
            with open(filepath, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
        return payload

    @staticmethod
    def load_parameters(filepath: str) -> Dict[str, Any]:
        """Load serialized variational parameters from JSON."""
        with open(filepath, "r", encoding="utf-8") as fh:
            return json.load(fh)


__all__ = ["QAOASolver", "QAOAResult"]
