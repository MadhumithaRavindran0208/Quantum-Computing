"""
Statevector Simulation, NISQ Noise Modeling, and Finite-Shot Measurement Engine.
CIT – IBM Qiskit Fall Fest 2026

Handles exact computational-basis state amplitudes, expectations, and finite-shot
sampling while strictly preserving repeated shot outcomes (no np.unique truncation
before evaluating the empirical valid-shot ratio).

Includes NISQ hardware noise channel emulation (depolarizing error) and
approximation ratio tracking inspired by hybrid quantum satellite optimization research.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
from quantumflow.qubo_builder import Qubo


@dataclass
class SamplingResult:
    """Outcome of finite-shot measurement sampling, validation, and noise analysis."""
    total_shots: int
    valid_shots_count: int
    invalid_shots_count: int
    valid_sample_frac: float
    chosen_int: Optional[int]
    chosen_bitstring: Optional[str]
    best_energy: float
    decoded_paths: Optional[List[List[int]]]
    is_strictly_feasible: bool
    empirical_counts: Dict[int, int]
    noise_rate: float = 0.0
    approx_ratio: float = 1.0


def sample_measurement_shots(
    qubo: Qubo,
    probabilities: np.ndarray,
    shots: int = 2048,
    rng: Optional[np.random.Generator] = None,
    noise_rate: float = 0.0
) -> SamplingResult:
    """
    Sample quantum measurement shots from the computational-basis probability distribution,
    with optional NISQ depolarizing noise channel modeling.
    
    CRITICAL SCIENTIFIC PRINCIPLES:
    1. Preserves repeated shot outcomes without calling np.unique() prior to calculating
       the fraction of valid shots:
           valid_sample_frac = (number of valid sampled shots) / (total sampled shots).
    2. Realistic NISQ depolarizing noise emulation:
           p_noisy(x) = (1 - noise_rate) * p_ideal(x) + noise_rate / (2^n)
       modeling decoherence and gate infidelities on shallow-depth QAOA circuits.
    3. Approximation ratio tracking:
           approx_ratio = (E_worst - E_chosen) / (E_worst - E_optimum)
    """
    n = qubo.num_variables
    if rng is None:
        rng = np.random.default_rng(42)

    total_states = 2 ** n
    # Normalize probabilities to ensure sum == 1.0 exactly
    prob_normalized = probabilities / probabilities.sum()

    # Apply depolarizing noise channel if noise_rate > 0
    clamped_noise = min(max(float(noise_rate), 0.0), 1.0)
    if clamped_noise > 0.0:
        prob_normalized = (1.0 - clamped_noise) * prob_normalized + (clamped_noise / total_states)
        prob_normalized /= prob_normalized.sum()

    # Draw all individual measurement shots
    sampled_shots = rng.choice(total_states, size=shots, p=prob_normalized)

    # Compute empirical frequency counts of all observed basis states
    unique_states, counts = np.unique(sampled_shots, return_counts=True)
    empirical_counts = {int(state): int(cnt) for state, cnt in zip(unique_states, counts)}

    # Evaluate feasibility for each unique observed state
    feasibility_map = {}
    energy_map = {}
    for state in unique_states:
        paths, ok, _ = qubo.decode(state)
        feasibility_map[state] = ok
        energy_map[state] = qubo.evaluate_bitstring(state)

    # Count valid shots across the entire raw sample array (preserving multiplicity)
    valid_shots_count = sum(feasibility_map[int(s)] for s in sampled_shots)
    invalid_shots_count = shots - valid_shots_count
    valid_sample_frac = valid_shots_count / shots

    # Select the lowest-energy feasible observed shot
    feasible_unique = [s for s in unique_states if feasibility_map[s]]
    if feasible_unique:
        chosen_int = int(min(feasible_unique, key=lambda s: energy_map[s]))
        best_energy = energy_map[chosen_int]
        decoded_paths, is_strictly_feasible, _ = qubo.decode(chosen_int)
    else:
        # If no feasible shot observed, choose lowest energy observed overall
        chosen_int = int(min(unique_states, key=lambda s: energy_map[s]))
        best_energy = energy_map[chosen_int]
        decoded_paths = None
        is_strictly_feasible = False

    chosen_bitstring = format(chosen_int, f"0{n}b") if chosen_int is not None else None

    # Calculate approximation ratio relative to state space range
    sample_energies = list(energy_map.values())
    e_min = min(sample_energies) if sample_energies else best_energy
    e_max = max(sample_energies) if sample_energies else best_energy
    denom = e_max - e_min
    approx_ratio = float((e_max - best_energy) / denom) if denom > 1e-9 else 1.0

    return SamplingResult(
        total_shots=shots,
        valid_shots_count=valid_shots_count,
        invalid_shots_count=invalid_shots_count,
        valid_sample_frac=valid_sample_frac,
        chosen_int=chosen_int,
        chosen_bitstring=chosen_bitstring,
        best_energy=best_energy,
        decoded_paths=decoded_paths,
        is_strictly_feasible=is_strictly_feasible,
        empirical_counts=empirical_counts,
        noise_rate=clamped_noise,
        approx_ratio=approx_ratio
    )
