"""
Backend B: Qiskit QAOAAnsatz with Transpilation and Randomized Restarts.
CIT – IBM Qiskit Fall Fest 2026

Preserves the Qiskit library ansatz implementation from Source B:
- QAOAAnsatz from qiskit.circuit.library
- Circuit transpilation targeting standard basis gates: ['rz', 'rx', 'h', 'cx']
- SciPy COBYLA classical optimization with multiple randomized restarts
- Exact Statevector evaluation using diagonal QUBO spectrum: <H> = sum_x |psi(x)|^2 * E(x)
- Full finite-shot measurement sampling and validation
"""

import time
from typing import Dict, List, Tuple, Optional, Any, Sequence
import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
try:
    from qiskit.circuit.library import qaoa_ansatz as _build_qaoa_ansatz
except ImportError:
    from qiskit.circuit.library import QAOAAnsatz as _build_qaoa_ansatz
from qiskit.quantum_info import Statevector

from quantumflow.qubo_builder import Qubo
from quantumflow.ising import to_ising
from quantumflow.simulation import sample_measurement_shots
from quantumflow.reproducibility import ExperimentReproducibility
from .common import BaseQAOABackend, QAOAResult, linear_ramp_schedule


class QiskitAnsatzBackend(BaseQAOABackend):
    """Qiskit Library QAOAAnsatz backend with transpilation and multi-start COBYLA."""

    def __init__(self):
        super().__init__(name="Qiskit QAOAAnsatz")

    def build_bound_circuit(
        self,
        qubo: Qubo,
        reps: int = 3,
        optimal_theta: Optional[Sequence[float]] = None,
        optimal_gamma: Optional[Sequence[float]] = None,
        optimal_beta: Optional[Sequence[float]] = None,
        measure: bool = False,
    ) -> QuantumCircuit:
        """Bind pre-trained variational parameters onto transpiled QAOA ansatz."""
        cost_op, _ = to_ising(qubo)
        raw_ansatz = _build_qaoa_ansatz(cost_op, reps=reps)
        ansatz = transpile(raw_ansatz, basis_gates=["rz", "rx", "h", "cx"], optimization_level=0)

        if optimal_theta is not None:
            theta_vec = np.asarray(optimal_theta, dtype=float)
        elif optimal_gamma is not None and optimal_beta is not None:
            # Map accurately according to Qiskit parameter names
            g_list = [float(x) for x in optimal_gamma]
            b_list = [float(x) for x in optimal_beta]
            g_idx = 0
            b_idx = 0
            ordered = []
            for p in ansatz.parameters:
                pname = p.name.lower()
                if pname.startswith("γ") or "gamma" in pname:
                    ordered.append(g_list[g_idx])
                    g_idx += 1
                else:
                    ordered.append(b_list[b_idx])
                    b_idx += 1
            theta_vec = np.asarray(ordered, dtype=float)
        else:
            raise ValueError("Must supply optimal_theta or both (optimal_gamma, optimal_beta).")

        bound_qc = ansatz.assign_parameters(theta_vec)
        if measure:
            bound_qc.measure_all()
        return bound_qc

    def solve(
        self,
        qubo: Qubo,
        reps: int = 3,
        seed: int = 0,
        maxiter: int = 150,
        restarts: int = 3,
        shots: int = 2048,
        optimizer: str = "COBYLA",
        optimal_theta: Optional[Sequence[float]] = None,
        optimal_gamma: Optional[Sequence[float]] = None,
        optimal_beta: Optional[Sequence[float]] = None,
    ) -> QAOAResult:
        t0 = time.perf_counter()
        n = qubo.num_variables
        rep_mgr = ExperimentReproducibility(master_seed=seed)
        param_rng = rep_mgr.get_qaoa_param_rng()
        sampling_rng = rep_mgr.get_sampling_rng()

        cost_op, ising_offset = to_ising(qubo)
        all_energies = qubo.compute_all_energies()

        # Build and transpile QAOA ansatz
        raw_ansatz = _build_qaoa_ansatz(cost_op, reps=reps)
        ansatz = transpile(
            raw_ansatz,
            basis_gates=["rz", "rx", "h", "cx"],
            optimization_level=0
        )

        def probs(theta: np.ndarray) -> np.ndarray:
            return Statevector(ansatz.assign_parameters(theta)).probabilities()

        # Inference-only path when pre-trained parameters are supplied
        if optimal_theta is not None or (optimal_gamma is not None and optimal_beta is not None):
            bound_qc = self.build_bound_circuit(
                qubo=qubo, reps=reps, optimal_theta=optimal_theta,
                optimal_gamma=optimal_gamma, optimal_beta=optimal_beta, measure=False
            )
            if optimal_theta is not None:
                best_x = np.asarray(optimal_theta, dtype=float)
            else:
                best_x = np.asarray(list(optimal_beta) + list(optimal_gamma), dtype=float)
            final_probs = Statevector(bound_qc).probabilities()
            exp_energy = float(final_probs @ all_energies)
            best_history = [exp_energy]
            total_nfev = 0
            t_opt = time.perf_counter() - t0
        else:
            best_res = None
            best_history = []
            total_nfev = 0

            # Multi-start COBYLA loop initialized with adiabatic linear-ramp warm-start
            ramp_dts = [0.4, 0.7, 0.55]
            for restart_idx in range(max(1, restarts)):
                trace: List[float] = []

                def f(theta: np.ndarray) -> float:
                    v = float(probs(theta) @ all_energies)
                    trace.append(v)
                    return v

                dt = ramp_dts[restart_idx % len(ramp_dts)]
                gammas0, betas0 = linear_ramp_schedule(reps, dt=dt)
                if restart_idx >= 2:
                    gammas0 = gammas0 + param_rng.normal(0.0, 0.08, reps)
                    betas0 = betas0 + param_rng.normal(0.0, 0.08, reps)

                init_theta = np.concatenate([betas0, gammas0])
                r = minimize(
                    f,
                    init_theta,
                    method="COBYLA",
                    options={"maxiter": maxiter, "rhobeg": 0.25}
                )
                total_nfev += getattr(r, "nfev", len(trace))

                if best_res is None or r.fun < best_res.fun:
                    best_res = r
                    best_history = trace

            best_x = best_res.x
            final_probs = probs(best_x)
            exp_energy = float(best_res.fun)
            bound_qc = ansatz.assign_parameters(best_x)
            t_opt = time.perf_counter() - t0

        # Sample measurement shots using centralized sampling engine
        sampling_res = sample_measurement_shots(
            qubo=qubo,
            probabilities=final_probs,
            shots=shots,
            rng=sampling_rng
        )

        # Gate telemetry
        gate_counts = dict(ansatz.count_ops())
        two_qubit_count = sum(gate_counts.get(k, 0) for k in ["cx", "cz", "rzz"])

        # Energy gap vs exact ground state
        e_ground = float(all_energies.min())
        energy_gap = float((sampling_res.best_energy - e_ground) / abs(e_ground)) if abs(e_ground) > 1e-9 else 0.0

        # Ground state measurement probability
        ground_mask = np.isclose(all_energies, e_ground, atol=1e-6)
        p_ground = float(final_probs[ground_mask].sum())

        # Extract optimal beta and gamma accurately according to Qiskit parameter names
        gamma_vals = []
        beta_vals = []
        for param, val in zip(ansatz.parameters, best_x):
            pname = param.name.lower()
            if pname.startswith("γ") or "gamma" in pname:
                gamma_vals.append(float(val))
            else:
                beta_vals.append(float(val))

        return QAOAResult(
            backend_name=self.name,
            num_qubits=n,
            reps=reps,
            optimal_gamma=gamma_vals,
            optimal_beta=beta_vals,
            expected_energy=exp_energy,
            best_energy=float(sampling_res.best_energy),
            history=best_history,
            nfev=total_nfev,
            circuit_depth=ansatz.depth(),
            gate_counts=gate_counts,
            two_qubit_gate_count=two_qubit_count,
            execution_time_s=t_opt,
            chosen_int=sampling_res.chosen_int,
            chosen_bitstring=sampling_res.chosen_bitstring,
            decoded_paths=sampling_res.decoded_paths,
            is_strictly_feasible=sampling_res.is_strictly_feasible,
            valid_sample_frac=sampling_res.valid_sample_frac,
            p_ground=p_ground,
            energy_gap=energy_gap,
            seed=seed,
            probabilities=final_probs,
            all_energies=all_energies,
            circuit=bound_qc,
            optimal_theta=[float(v) for v in best_x],
        )
