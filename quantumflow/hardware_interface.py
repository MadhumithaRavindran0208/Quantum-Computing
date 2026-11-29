"""
Modular IBM Quantum Hardware and Simulation Runtime Interface.
CIT – IBM Qiskit Fall Fest 2026

Manages decoupled execution targets:
    1. Exact local Statevector (deterministic simulation)
    2. Local finite-shot Aer/Sampler simulation
    3. Mock noisy backend simulation
    4. IBM Quantum Runtime Service (remote hardware execution via Qiskit Runtime)

Design guarantees:
    - Zero credentials or API tokens embedded in source control.
    - Local execution never requires network access or IBM credentials.
    - Validates transpiled circuits against target hardware coupling maps and basis gates.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List, Union
import os
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector


class ExecutionMode:
    STATEVECTOR = "statevector"
    LOCAL_SHOTS = "local_shots"
    NOISY_EMULATOR = "noisy_emulator"
    IBM_HARDWARE = "ibm_hardware"
    QBRAID_CLOUD = "qbraid_cloud"
    DUAL_STAGE = "dual_stage"


@dataclass
class DualStageResult:
    """
    Structured output of the decoupled Two-Phase Quantum Execution Pipeline:
      Stage 1: Classical optimization on local simulator (training_backend)
      Stage 2: Bound & transpiled circuit sampling on real QPU / emulator (execution_backend)
    """
    training_backend: str
    execution_backend: str
    sim_result: Dict[str, Any]
    hw_result: Dict[str, Any]
    trained_parameters: Dict[str, Any]
    sim_probabilities: np.ndarray
    hw_probabilities: np.ndarray
    sim_expectation: float
    hw_expectation: float
    sim_chosen_paths: Optional[List[List[int]]]
    hw_chosen_paths: Optional[List[List[int]]]
    comparison_metrics: Dict[str, Any] = field(default_factory=dict)
    bound_circuit: Optional[QuantumCircuit] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize both simulator and hardware outputs alongside gap metrics."""
        return {
            "training_backend": self.training_backend,
            "execution_backend": self.execution_backend,
            "sim_expectation": float(self.sim_expectation),
            "hw_expectation": float(self.hw_expectation),
            "sim_time_s": float(self.sim_result.get("time_s", 0.0)),
            "hw_time_s": float(self.hw_result.get("time_s", 0.0)),
            "sim_nfev": int(self.sim_result.get("nfev", 0)),
            "hw_nfev": 0,
            "sim_depth": int(self.sim_result.get("depth", 0)),
            "hw_depth": int(self.hw_result.get("depth", 0)),
            "sim_paths": self.sim_chosen_paths,
            "hw_paths": self.hw_chosen_paths,
            "trained_parameters": self.trained_parameters,
            **self.comparison_metrics,
        }

    def to_side_by_side_rows(self, scenario_name: str = "custom", seed: int = 0) -> List[Dict[str, Any]]:
        """Return two aligned comparison rows (Simulator vs Hardware) for tabular views & CSV export."""
        m = self.comparison_metrics
        return [
            {
                "scenario": scenario_name,
                "seed": seed,
                "stage": "simulator_training",
                "backend": self.training_backend,
                "expectation": float(self.sim_expectation),
                "total_cost": m.get("sim_cost", float("nan")),
                "avg_latency": m.get("sim_avg_latency", float("nan")),
                "hop_count": m.get("sim_hop_count", 0.0),
                "feasible": bool(m.get("sim_feasible", False)),
                "valid_sample_frac": float(m.get("sim_valid_sample_frac", 0.0)),
                "p_ground": float(m.get("sim_p_ground", 0.0)),
                "approx_ratio": float(m.get("sim_approx_ratio", 0.0)),
                "nfev": int(self.sim_result.get("nfev", 0)),
                "circuit_depth": int(self.sim_result.get("depth", 0)),
                "time_s": float(self.sim_result.get("time_s", 0.0)),
            },
            {
                "scenario": scenario_name,
                "seed": seed,
                "stage": "hardware_execution",
                "backend": self.execution_backend,
                "expectation": float(self.hw_expectation),
                "total_cost": m.get("hw_cost", float("nan")),
                "avg_latency": m.get("hw_avg_latency", float("nan")),
                "hop_count": m.get("hw_hop_count", 0.0),
                "feasible": bool(m.get("hw_feasible", False)),
                "valid_sample_frac": float(m.get("hw_valid_sample_frac", 0.0)),
                "p_ground": float(m.get("hw_p_ground", 0.0)),
                "approx_ratio": float(m.get("hw_approx_ratio", 0.0)),
                "nfev": 0,
                "circuit_depth": int(self.hw_result.get("depth", 0)),
                "time_s": float(self.hw_result.get("time_s", 0.0)),
            },
        ]


class QuantumExecutionManager:
    """
    Manages decoupled quantum circuit compilation, training-vs-execution orchestration,
    and execution across local simulators and cloud QPU targets.
    """

    def __init__(
        self,
        mode: str = ExecutionMode.STATEVECTOR,
        backend_name: Optional[str] = None,
        training_backend: str = ExecutionMode.STATEVECTOR,
        execution_backend: Optional[Union[str, Any]] = None,
    ):
        self.mode = mode.lower()
        self.backend_name = backend_name
        self.training_backend = training_backend
        self.execution_backend = execution_backend
        self._runtime_service = None

    def execute_statevector(self, circuit: QuantumCircuit) -> np.ndarray:
        """Execute local exact statevector simulation."""
        sv = Statevector(circuit)
        if not sv.is_valid():
            raise ValueError("Statevector is invalid or unnormalized.")
        return sv.probabilities()

    def execute_finite_shots(
        self,
        circuit: QuantumCircuit,
        shots: int = 2048,
        seed: Optional[int] = 42
    ) -> np.ndarray:
        """
        Execute local shot-based measurement sampling.
        Computes exact basis probabilities and samples finite measurement outcomes.
        """
        probs = self.execute_statevector(circuit)
        rng = np.random.default_rng(seed)
        total_states = len(probs)
        sampled_shots = rng.choice(total_states, size=shots, p=probs / probs.sum())
        counts = np.bincount(sampled_shots, minlength=total_states)
        return counts / float(shots)

    def validate_for_ibm_hardware(
        self,
        circuit: QuantumCircuit,
        basis_gates: Optional[List[str]] = None,
        coupling_map: Optional[List[List[int]]] = None
    ) -> Dict[str, Any]:
        """
        Validate circuit depth, qubit count, and connectivity against target IBM hardware specs.
        """
        if basis_gates is None:
            basis_gates = ["rz", "sx", "x", "cx", "reset"]

        transpiled_circuit = transpile(
            circuit,
            basis_gates=basis_gates,
            coupling_map=coupling_map,
            optimization_level=1
        )

        ops = dict(transpiled_circuit.count_ops())
        return {
            "num_qubits": transpiled_circuit.num_qubits,
            "depth": transpiled_circuit.depth(),
            "operations": ops,
            "two_qubit_gates": ops.get("cx", 0) + ops.get("cz", 0),
            "is_hardware_transpiled": True
        }

    def connect_ibm_runtime(self, channel: str = "ibm_quantum", instance: Optional[str] = None) -> bool:
        """
        Connect to IBM Quantum Runtime service using external environment credentials.
        Never embeds API tokens in source code.
        """
        token = os.environ.get("IBMQ_API_TOKEN") or os.environ.get("QISKIT_IBM_TOKEN")
        if not token:
            return False

        try:
            from qiskit_ibm_runtime import QiskitRuntimeService
            self._runtime_service = QiskitRuntimeService(channel=channel, token=token, instance=instance)
            return True
        except ImportError:
            return False
        except Exception:
            return False

    def run_dual_stage(
        self,
        qubo: Any,
        scenario: Optional[Any] = None,
        reps: int = 3,
        seed: int = 0,
        maxiter: int = 150,
        restarts: int = 3,
        shots: int = 2048,
        training_backend: Optional[str] = None,
        execution_backend: Optional[Any] = None,
        ibm_token: Optional[str] = None,
        ibm_channel: Optional[str] = None,
        ibm_instance: Optional[str] = None,
        ibm_backend_name: Optional[str] = None,
        qbraid_api_key: Optional[str] = None,
        qbraid_device_id: Optional[str] = None,
        qbraid_device: Optional[Any] = None,
        noise_rate: float = 0.03,
        save_params_path: Optional[str] = None,
    ) -> DualStageResult:
        """
        Execute the decoupled Train-on-Simulator -> Run-on-Hardware pipeline:
          Phase 1: Optimize variational (gamma, beta) angles on `training_backend` (simulator).
          Phase 2: Bind parameters onto a transpiled circuit and sample once on `execution_backend`.
          Phase 3: Evaluate side-by-side expectations, distributions, feasibility, and gap metrics.
        """
        from quantumflow.qaoa import (
            train_qaoa_parameters,
            export_trained_parameters,
            build_bound_circuit,
            run_qaoa,
            run_qaoa_ibm,
            run_qaoa_qbraid,
        )
        from quantumflow.evaluator import compare_simulator_vs_hardware

        resolved_train = str(training_backend or self.training_backend or ExecutionMode.STATEVECTOR)
        target_exec = execution_backend if execution_backend is not None else self.execution_backend

        # Phase 1: Local Simulator Optimization
        train_noise = float(noise_rate) if resolved_train == ExecutionMode.NOISY_EMULATOR else 0.0
        sim_res = train_qaoa_parameters(
            qubo,
            reps=reps,
            seed=seed,
            maxiter=maxiter,
            restarts=restarts,
            shots=shots,
            noise_rate=train_noise,
            save_path=save_params_path,
        )
        trained_params = export_trained_parameters(sim_res, reps=reps, filepath=save_params_path)
        bound_qc = build_bound_circuit(
            qubo,
            reps=reps,
            optimal_theta=trained_params["optimal_theta"],
            measure=True,
            optimization_level=1,
        )

        # Phase 2: Hardware / QPU Execution (inference-only parameter transfer, optimizer bypassed)
        resolved_backend_label = self.backend_name or "GenericBackendV2"
        if qbraid_device is not None or qbraid_device_id is not None or (
            isinstance(target_exec, str) and "qbraid" in target_exec.lower()
        ):
            dev_id = qbraid_device_id or (
                target_exec if isinstance(target_exec, str) and ":" in target_exec else "qbraid:qbraid:sim:qir-sv"
            )
            hw_res = run_qaoa_qbraid(
                qubo,
                reps=reps,
                seed=seed,
                shots=shots,
                api_key=qbraid_api_key,
                device_id=dev_id,
                device=qbraid_device,
                optimal_theta=trained_params["optimal_theta"],
            )
            resolved_backend_label = str(hw_res.get("device_id", dev_id))
        elif (
            (target_exec is not None and not isinstance(target_exec, str))
            or ibm_backend_name is not None
            or ibm_token is not None
            or (isinstance(target_exec, str) and target_exec.lower() in ("ibm", ExecutionMode.IBM_HARDWARE, "qpu"))
        ):
            backend_obj = target_exec if (target_exec is not None and not isinstance(target_exec, str)) else None
            hw_res = run_qaoa_ibm(
                qubo,
                reps=reps,
                seed=seed,
                shots=shots,
                token=ibm_token,
                channel=ibm_channel,
                instance=ibm_instance,
                backend_name=ibm_backend_name or self.backend_name,
                backend=backend_obj,
                optimal_theta=trained_params["optimal_theta"],
            )
            resolved_backend_label = str(hw_res.get("backend_name", ibm_backend_name or "ibm_hardware"))
        elif target_exec == ExecutionMode.LOCAL_SHOTS or target_exec == ExecutionMode.NOISY_EMULATOR:
            hw_res = run_qaoa(
                qubo,
                reps=reps,
                seed=seed,
                shots=shots,
                noise_rate=noise_rate,
                optimal_theta=trained_params["optimal_theta"],
            )
            resolved_backend_label = f"{target_exec}(noise={noise_rate:.2f})"
        else:
            # Offline hardware-topology & shot-sampling emulation via Qiskit GenericBackendV2
            try:
                from qiskit.providers.fake_provider import GenericBackendV2
                n_q = len(qubo.Q)
                mock_qpu = GenericBackendV2(
                    num_qubits=max(2, n_q),
                    basis_gates=["rz", "rx", "sx", "x", "cx"],
                    seed=seed,
                )
                hw_res = run_qaoa_ibm(
                    qubo,
                    reps=reps,
                    seed=seed,
                    shots=shots,
                    backend=mock_qpu,
                    optimal_theta=trained_params["optimal_theta"],
                )
                resolved_backend_label = str(hw_res.get("backend_name", mock_qpu.name))
            except Exception:
                hw_res = run_qaoa(
                    qubo,
                    reps=reps,
                    seed=seed,
                    shots=shots,
                    noise_rate=noise_rate,
                    optimal_theta=trained_params["optimal_theta"],
                )
                resolved_backend_label = f"noisy_emulator(noise={noise_rate:.2f})"

        hw_res = dict(hw_res)
        hw_res["nfev"] = 0  # Parameter optimization is strictly performed in Phase 1

        # Phase 3: Compare Simulator vs Hardware Distributions & Routing Cost
        comp = compare_simulator_vs_hardware(
            sim_res,
            hw_res,
            scenario=scenario,
            lnorm=getattr(qubo, "lnorm", None),
        )

        return DualStageResult(
            training_backend=resolved_train,
            execution_backend=resolved_backend_label,
            sim_result=sim_res,
            hw_result=hw_res,
            trained_parameters=trained_params,
            sim_probabilities=np.asarray(sim_res["probs"], dtype=float),
            hw_probabilities=np.asarray(hw_res["probs"], dtype=float),
            sim_expectation=float(sim_res.get("expectation", 0.0)),
            hw_expectation=float(hw_res.get("expectation", 0.0)),
            sim_chosen_paths=sim_res.get("paths"),
            hw_chosen_paths=hw_res.get("paths"),
            comparison_metrics=comp,
            bound_circuit=bound_qc,
        )
