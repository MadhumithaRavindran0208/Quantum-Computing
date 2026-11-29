"""
Backend A: Custom Parameterized QAOA Circuit Builder and Optimizer.
CIT – IBM Qiskit Fall Fest 2026

Preserves the explicit quantum gate construction from Source A:
- QuantumCircuit with ParameterVector('gamma', p) and ParameterVector('beta', p)
- Hadamard superposition initial state |+>^N
- Parameterized cost unitary using explicit RZ and RZZ rotations
- Parameterized mixer unitary using explicit RX rotations
- Supports multiple classical optimizers: COBYLA, SLSQP, Nelder-Mead
- Exact Statevector expectation value evaluation
"""

import time
from typing import Dict, List, Tuple, Optional, Any, Sequence
import numpy as np
import scipy.optimize as opt
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp, Statevector

from quantumflow.qubo_builder import Qubo
from quantumflow.ising import to_ising
from quantumflow.simulation import sample_measurement_shots
from quantumflow.reproducibility import ExperimentReproducibility
from .common import BaseQAOABackend, QAOAResult, linear_ramp_schedule


class CustomQAOABackend(BaseQAOABackend):
    """Custom Parameterized QAOA Quantum Circuit backend."""

    def __init__(self):
        super().__init__(name="Custom Parameterized QAOA")

    def build_circuit(
        self,
        cost_operator: SparsePauliOp,
        num_qubits: int,
        reps: int
    ) -> Tuple[QuantumCircuit, ParameterVector, ParameterVector]:
        """Construct parameterized alternating cost and mixer layers."""
        qc = QuantumCircuit(num_qubits)
        gamma = ParameterVector("gamma", reps)
        beta = ParameterVector("beta", reps)

        # 1. Equal superposition initial state
        qc.h(range(num_qubits))

        # 2. Alternating layers
        for p_idx in range(reps):
            # Cost evolution U_C(gamma) = exp(-i * gamma * H_C)
            for pauli_str, coeff in cost_operator.to_list():
                if abs(coeff) < 1e-12:
                    continue
                # Qiskit Pauli string: qubit i is character (num_qubits - 1 - i)
                active = [
                    q_idx for q_idx, ch in enumerate(reversed(pauli_str)) if ch == "Z"
                ]
                if len(active) == 1:
                    qc.rz(2.0 * coeff * gamma[p_idx], active[0])
                elif len(active) == 2:
                    qc.rzz(2.0 * coeff * gamma[p_idx], active[0], active[1])

            # Transverse-field mixer evolution U_M(beta) = exp(-i * beta * Sum_i X_i)
            for q_idx in range(num_qubits):
                qc.rx(2.0 * beta[p_idx], q_idx)

        return qc, gamma, beta

    def build_bound_circuit(
        self,
        qubo: Qubo,
        reps: int = 3,
        optimal_theta: Optional[Sequence[float]] = None,
        optimal_gamma: Optional[Sequence[float]] = None,
        optimal_beta: Optional[Sequence[float]] = None,
        measure: bool = False,
    ) -> QuantumCircuit:
        """Bind pre-trained variational parameters directly onto Custom QAOA circuit."""
        cost_op, _ = to_ising(qubo)
        qc, gamma_params, beta_params = self.build_circuit(cost_op, qubo.num_variables, reps)
        if optimal_gamma is not None and optimal_beta is not None:
            g_vals, b_vals = list(optimal_gamma), list(optimal_beta)
        elif optimal_theta is not None:
            # optimal_theta from QAOAResult uses [beta_0..beta_{p-1}, gamma_0..gamma_{p-1}]
            b_vals = list(optimal_theta[:reps])
            g_vals = list(optimal_theta[reps:])
        else:
            raise ValueError("Must supply either (optimal_gamma, optimal_beta) or optimal_theta.")
        binding = {}
        for idx in range(reps):
            binding[gamma_params[idx]] = float(g_vals[idx])
            binding[beta_params[idx]] = float(b_vals[idx])
        bound_qc = qc.assign_parameters(binding)
        if measure:
            bound_qc.measure_all()
        return bound_qc

    def solve(
        self,
        qubo: Qubo,
        reps: int = 3,
        seed: int = 0,
        maxiter: int = 150,
        restarts: int = 1,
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
        qc, gamma_params, beta_params = self.build_circuit(cost_op, n, reps)

        # Compute full energy spectrum for exact evaluation
        all_energies = qubo.compute_all_energies() if n <= 20 else None

        # Inference-only path when pre-trained parameters are provided
        if (optimal_gamma is not None and optimal_beta is not None) or optimal_theta is not None:
            if optimal_gamma is not None and optimal_beta is not None:
                best_g = [float(x) for x in optimal_gamma]
                best_b = [float(x) for x in optimal_beta]
            else:
                best_b = [float(x) for x in optimal_theta[:reps]]
                best_g = [float(x) for x in optimal_theta[reps:]]

            optimal_qc = self.build_bound_circuit(qubo, reps=reps, optimal_gamma=best_g, optimal_beta=best_b, measure=False)
            final_sv = Statevector(optimal_qc)
            probs = final_sv.probabilities()
            exp_energy = float(final_sv.expectation_value(cost_op).real) + ising_offset
            t_opt = time.perf_counter() - t0
            total_nfev = 0
            best_history = [exp_energy]
            best_x = np.asarray(best_g + best_b, dtype=float)
        else:
            best_res = None
            best_history = []
            total_nfev = 0

            # Run classical optimization with adiabatic linear-ramp warm-start and optional restarts
            ramp_dts = [0.4, 0.7, 0.55]
            for restart_idx in range(max(1, restarts)):
                trace: List[float] = []

                dt = ramp_dts[restart_idx % len(ramp_dts)]
                init_gamma, init_beta = linear_ramp_schedule(reps, dt=dt)
                if restart_idx >= 2:
                    init_gamma = init_gamma + param_rng.normal(0.0, 0.08, reps)
                    init_beta = init_beta + param_rng.normal(0.0, 0.08, reps)
                x0 = np.concatenate([init_gamma, init_beta])

                def objective(params: np.ndarray) -> float:
                    binding = {}
                    for idx in range(reps):
                        binding[gamma_params[idx]] = params[idx]
                        binding[beta_params[idx]] = params[reps + idx]

                    bound_qc = qc.assign_parameters(binding)
                    sv = Statevector(bound_qc)
                    exp_val = float(sv.expectation_value(cost_op).real) + ising_offset
                    trace.append(exp_val)
                    return exp_val

                opt_name = optimizer.upper()
                options = {"maxiter": maxiter}
                if opt_name == "COBYLA":
                    options["rhobeg"] = 0.25
                elif opt_name == "SLSQP":
                    options["ftol"] = 1e-4

                res = opt.minimize(objective, x0=x0, method=opt_name, options=options)
                total_nfev += getattr(res, "nfev", len(trace))

                if best_res is None or res.fun < best_res.fun:
                    best_res = res
                    best_history = trace

            best_x = best_res.x
            best_g = best_x[:reps].tolist()
            best_b = best_x[reps:].tolist()
            optimal_qc = self.build_bound_circuit(qubo, reps=reps, optimal_gamma=best_g, optimal_beta=best_b, measure=False)
            final_sv = Statevector(optimal_qc)
            probs = final_sv.probabilities()
            exp_energy = float(best_res.fun)
            t_opt = time.perf_counter() - t0

        # Sample measurement shots using centralized sampling engine
        sampling_res = sample_measurement_shots(
            qubo=qubo,
            probabilities=probs,
            shots=shots,
            rng=sampling_rng
        )

        # Gate telemetry
        gate_counts = dict(optimal_qc.count_ops())
        two_qubit_count = sum(gate_counts.get(k, 0) for k in ["rzz", "cx", "cz"])

        # Energy gap vs exact ground state
        e_ground = float(all_energies.min()) if all_energies is not None else float(sampling_res.best_energy)
        energy_gap = float((sampling_res.best_energy - e_ground) / abs(e_ground)) if all_energies is not None and abs(e_ground) > 1e-9 else 0.0

        p_ground = 0.0
        if all_energies is not None:
            ground_mask = np.isclose(all_energies, e_ground, atol=1e-6)
            p_ground = float(probs[ground_mask].sum())

        return QAOAResult(
            backend_name=self.name,
            num_qubits=n,
            reps=reps,
            optimal_gamma=best_g,
            optimal_beta=best_b,
            expected_energy=exp_energy,
            best_energy=float(sampling_res.best_energy),
            history=best_history,
            nfev=total_nfev,
            circuit_depth=optimal_qc.depth(),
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
            probabilities=probs,
            all_energies=all_energies,
            circuit=optimal_qc,
            optimal_theta=best_b + best_g,
        )
