"""
Run QuantumFlow on a REAL IBM Quantum backend.

Phase 1: optimize QAOA parameters locally with Qiskit Statevector.
Phase 2: transpile the bound circuit for an IBM backend and submit with IBM Runtime SamplerV2.

Examples (PowerShell):
    $env:IBM_QUANTUM_API_KEY = "YOUR_IBM_API_KEY"
    py run_ibm.py --scenario normal --flows 2 --k 2 --shots 1024

    py run_ibm.py --scenario failure --flows 2 --k 2 --backend ibm_backend_name

Optional:
    --instance YOUR_IBM_QUANTUM_CRN
    --backend BACKEND_NAME
    --list-backends
"""
import argparse
import getpass
import os
import sys
import pandas as pd

from quantumflow.network import build_scenario, candidate_paths
from quantumflow.qubo_builder import build_qubo
from quantumflow.hardware_interface import QuantumExecutionManager, ExecutionMode
from quantumflow.benchmark import run_instance
from quantumflow.metrics import evaluate, compute_hop_counts


def _get_api_key(cli_value):
    return (
        cli_value
        or os.environ.get("IBM_QUANTUM_API_KEY")
        or os.environ.get("IBM_QUANTUM_TOKEN")
        or os.environ.get("QISKIT_IBM_TOKEN")
    )


def main():
    ap = argparse.ArgumentParser(
        description="Train QuantumFlow QAOA locally, then execute on a real IBM Quantum QPU."
    )
    ap.add_argument("--scenario", default="normal",
                    choices=["normal", "surge", "failure", "multi_failure"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flows", type=int, default=2)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--maxiter", type=int, default=100)
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--token", default=None, help="IBM Quantum API key. Prefer environment variable.")
    ap.add_argument("--channel", default="ibm_quantum_platform",
                    choices=["ibm_quantum_platform", "ibm_cloud"])
    ap.add_argument("--instance", default=os.environ.get("IBM_QUANTUM_INSTANCE"),
                    help="Optional IBM Quantum service instance CRN.")
    ap.add_argument("--backend", default=None,
                    help="Optional real IBM backend name. Defaults to least-busy operational QPU.")
    ap.add_argument("--list-backends", action="store_true",
                    help="List available operational IBM quantum backends and exit.")
    ap.add_argument("--save-params", default="results/ibm_trained_parameters.json")
    ap.add_argument("--save-csv", default="results/ibm_dual_stage.csv")
    args = ap.parse_args()

    token = _get_api_key(args.token)
    if not token and not args.list_backends:
        if sys.stdin.isatty():
            token = getpass.getpass("IBM Quantum API key (input hidden): ").strip()
        if not token:
            ap.error(
                "IBM API key missing. Set IBM_QUANTUM_API_KEY or pass --token. "
                "Create a key in the IBM Quantum Platform dashboard."
            )

    # Authenticate and confirm a real QPU backend before spending time optimizing.
    from qiskit_ibm_runtime import QiskitRuntimeService
    service_kwargs = {"channel": args.channel}
    if token:
        service_kwargs["token"] = token
    if args.instance:
        service_kwargs["instance"] = args.instance

    print("[IBM] Connecting to IBM Quantum Platform...")
    service = QiskitRuntimeService(**service_kwargs)

    if args.list_backends:
        backends = service.backends(operational=True, simulator=False)
        for backend in backends:
            print(f"{backend.name:28s} | qubits={backend.num_qubits}")
        return

    n_qubits = args.flows * args.k
    if args.backend:
        backend = service.backend(args.backend)
        if getattr(backend, "num_qubits", 0) < n_qubits:
            ap.error(f"Backend {args.backend} has fewer than {n_qubits} qubits.")
        if getattr(backend, "configuration", None) and backend.configuration().simulator:
            ap.error("The selected backend is a simulator. Choose a real IBM QPU backend.")
    else:
        backend = service.least_busy(
            operational=True, simulator=False, min_num_qubits=n_qubits
        )
    print(f"[IBM] Selected real QPU: {backend.name} ({backend.num_qubits} qubits)")

    scenario = build_scenario(args.scenario, args.seed, args.flows)
    baselines, _ = run_instance(
        scenario, k=args.k, reps=args.reps, seed=args.seed,
        maxiter=args.maxiter, restarts=2,
        solvers=["Dijkstra", "Greedy", "MILP", "Exact"],
    )
    candidates = candidate_paths(scenario["G"], scenario["flows"], k=args.k)
    qubo = build_qubo(scenario["G"], scenario["flows"], candidates)

    manager = QuantumExecutionManager(
        mode=ExecutionMode.DUAL_STAGE,
        backend_name=backend.name,
        training_backend=ExecutionMode.STATEVECTOR,
        execution_backend=ExecutionMode.IBM_HARDWARE,
    )

    print("[Phase 1/2] Training QAOA angles on local Qiskit Statevector...")
    print("[Phase 2/2] Transpiling and submitting the circuit to IBM Quantum...")
    dual = manager.run_dual_stage(
        qubo,
        scenario=scenario,
        reps=args.reps,
        seed=args.seed,
        maxiter=args.maxiter,
        restarts=2,
        shots=args.shots,
        ibm_token=token,
        ibm_channel=args.channel,
        ibm_instance=args.instance,
        ibm_backend_name=backend.name,
        save_params_path=args.save_params,
    )

    sim, qpu, comp = dual.sim_result, dual.hw_result, dual.comparison_metrics
    print("\n========== IBM QUANTUM JOB ==========")
    print(f"Backend       : {qpu.get('backend_name', backend.name)}")
    print(f"Job ID        : {qpu.get('job_id', 'not returned')}")
    print(f"Shots         : {args.shots}")
    print(f"Qubits        : {qpu.get('n_qubits')}")
    print(f"Transpiled depth: {qpu.get('depth')}")
    print(f"Valid samples : {qpu.get('valid_sample_frac', 0):.2%}")
    print(f"Expected QUBO energy: {qpu.get('expectation', float('nan')):.6f}")
    print("=====================================\n")

    rows = list(baselines)
    for row in dual.to_side_by_side_rows(scenario_name=scenario["name"], seed=args.seed):
        paths = sim["paths"] if row["stage"] == "simulator_training" else qpu["paths"]
        extra = (
            evaluate(scenario["G"], scenario["flows"], paths, qubo.lnorm)
            if paths is not None else
            {"avg_latency": float("nan"), "worst_latency": float("nan"),
             "max_util": float("nan"), "total_cost": float("nan"), "feasible": False}
        )
        rows.append({
            "scenario": scenario["name"],
            "seed": args.seed,
            "n_flows": len(scenario["flows"]),
            "solver": "QAOA local simulator" if row["stage"] == "simulator_training"
                      else f"QAOA IBM QPU ({qpu.get('backend_name', backend.name)})",
            "hop_count": compute_hop_counts(paths)["avg_hops"],
            "time_s": row["time_s"],
            **extra,
        })

    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    if args.save_csv:
        os.makedirs(os.path.dirname(args.save_csv) or ".", exist_ok=True)
        frame.to_csv(args.save_csv, index=False)
        print(f"\nSaved comparison CSV: {args.save_csv}")

    if qpu.get("paths") is not None:
        print("\nIBM QPU decoded routing plan:")
        for idx, ((source, target, demand), path) in enumerate(
            zip(scenario["flows"], qpu["paths"]), start=1
        ):
            print(f"Flow {idx}: {source} -> {target}, demand={demand}: {' -> '.join(map(str, path))}")
    else:
        print("\nNo valid one-path-per-flow bitstring was sampled on this QPU run.")
    print("\nNote: a completed IBM job is real hardware execution; it does not by itself demonstrate quantum advantage.")


if __name__ == "__main__":
    main()
