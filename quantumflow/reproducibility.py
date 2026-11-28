"""
Centralized Reproducibility and Seed Management for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Provides isolated, deterministic random number generators derived from a single
master seed using numpy.random.SeedSequence. Ensures that consuming random numbers
in one subsystem (e.g. traffic generation) does not perturb another (e.g. QAOA parameter
initialization or measurement sampling).
"""

from typing import Dict, Any, Optional
import random
import numpy as np


class ExperimentReproducibility:
    """
    Manages deterministic, decoupled random number generators for all experimental stages.
    
    Subsystems:
        - topology: Network topology generation and link weight assignment.
        - traffic: Multi-commodity flow endpoints and demand generation.
        - failure: Link failure selection and disruption injection.
        - qaoa_params: Initial variational angle (gamma, beta) selection.
        - sampling: Finite-shot quantum measurement sampling.
    """

    def __init__(self, master_seed: int = 42):
        self.master_seed = int(master_seed)
        # Derive independent child seeds using SeedSequence
        ss = np.random.SeedSequence(self.master_seed)
        # Spawn 5 distinct child SeedSequence objects
        child_sequences = ss.spawn(5)
        
        # Generate 32-bit integer seeds for each component
        self._topology_seed = int(child_sequences[0].generate_state(1)[0])
        self._traffic_seed = int(child_sequences[1].generate_state(1)[0])
        self._failure_seed = int(child_sequences[2].generate_state(1)[0])
        self._qaoa_param_seed = int(child_sequences[3].generate_state(1)[0])
        self._sampling_seed = int(child_sequences[4].generate_state(1)[0])

    @property
    def seeds_metadata(self) -> Dict[str, int]:
        """Return full reproducible seed manifest for experimental logging."""
        return {
            "master_seed": self.master_seed,
            "topology_seed": self._topology_seed,
            "traffic_seed": self._traffic_seed,
            "failure_seed": self._failure_seed,
            "qaoa_param_seed": self._qaoa_param_seed,
            "sampling_seed": self._sampling_seed,
        }

    def get_topology_python_rng(self) -> random.Random:
        """Returns isolated Python random.Random instance for topology generation."""
        return random.Random(self._topology_seed)

    def get_traffic_python_rng(self) -> random.Random:
        """Returns isolated Python random.Random instance for traffic generation."""
        return random.Random(self._traffic_seed)

    def get_failure_python_rng(self) -> random.Random:
        """Returns isolated Python random.Random instance for failure injection."""
        return random.Random(self._failure_seed)

    def get_traffic_numpy_rng(self) -> np.random.Generator:
        """Returns isolated NumPy Generator for continuous demand sampling."""
        return np.random.default_rng(self._traffic_seed)

    def get_qaoa_param_rng(self) -> np.random.Generator:
        """Returns isolated NumPy Generator for variational parameter initialization."""
        return np.random.default_rng(self._qaoa_param_seed)

    def get_sampling_rng(self) -> np.random.Generator:
        """Returns isolated NumPy Generator for shot-based measurement sampling."""
        return np.random.default_rng(self._sampling_seed)


def create_reproducible_suite(seed: Optional[int] = 42) -> ExperimentReproducibility:
    """Convenience factory function for ExperimentReproducibility."""
    if seed is None:
        seed = 42
    return ExperimentReproducibility(master_seed=seed)
