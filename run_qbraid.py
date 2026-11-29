"""Run QuantumFlow Dual-Stage QAOA on qBraid (Train on Simulator -> Sample on Cloud QPU/Simulator).

Examples:
    py run_qbraid.py --list-devices --api-key YOUR_QBRAID_KEY
    py run_qbraid.py --scenario failure --flows 3 --k 3 --device qbraid:qbraid:sim:qir-sv --save-csv results/qbraid_dual_stage.csv
    py run_qbraid.py --scenario normal --flows 3 --k 3 --device rigetti:rigetti:qpu:cepheus-1-108q --api-key YOUR_QBRAID_KEY
"""
import argparse
import json
import os
import pandas as pd
from quantumflow.network import build_scenario, candidate_paths
from quantumflow.qubo_builder import build_qubo
from quantumflow.hardware_interface import QuantumExecutionManager, ExecutionMode
from quantumflow.benchmark import run_instance
from quantumflow.metrics import evaluate, compute_hop_counts


def main():
    ap = argparse.ArgumentParser(description="Run QuantumFlow Dual-Stage QAOA on qBraid")
    ap.add_argument("--list-devices", action="store_true", help="List available qBraid devices and exit")
    ap.add_argument("--scenario", default="normal", choices=["normal", "surge", "failure", "multi_failure"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flows", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--maxiter", type=int, default=150)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--api-key", default=os.environ.get("QBRAID_API_KEY"))
    ap.add_argument("--device", default="qbraid:qbraid:sim:qir-sv", help="qBraid device ID")
    ap.add_argument("--mock-hardware", action="store_true", help="Run Stage 2 on offline GenericBackendV2 emulator")
    ap.add_argument("--params-file", default=None, help="Optional JSON of pre-trained parameters to skip Phase 1")
    ap.add_argument("--save-params", default=None, help="Optional JSON path to save trained QAOA parameters")
    ap.add_argument("--save-csv", default=None, help="Optional CSV path to save side-by-side Simulator vs qBraid outputs")
    args = ap.parse_args()

    if args.list_devices:
        from qbraid.runtime import QbraidProvider
        provider = QbraidProvider(api_key=args.api_key) if args.api_key else QbraidProvider()
        for d in provider.get_devices():
            print(f"{d.id:42s} | {d.name:28s} | {d.status}")
        return

    sc = build_scenario(args.scenario, args.seed, args.flows)
    baseline_rows, _ = run_instance(
        sc,
        k=args.k,
        reps=args.reps,
        seed=args.seed,
        maxiter=args.maxiter,
        restarts=3,
        solvers=["Dijkstra", "Greedy", "MILP", "Exact"],
    )

    cands = candidate_paths(sc["G"], sc["flows"], k=args.k)
    q = build_qubo(sc["G"], sc["flows"], cands)

    exec_target = None if args.mock_hardware else ExecutionMode.QBRAID_CLOUD
    mgr = QuantumExecutionManager(
        mode=ExecutionMode.DUAL_STAGE,
        backend_name=args.device,
        training_backend=ExecutionMode.STATEVECTOR,
        execution_backend=exec_target,
    )

    pretrained = None
    if args.params_file:
        with open(args.params_file, "r", encoding="utf-8") as fh:
            pretrained = json.load(fh)
        print(f"[Phase 1 Skipped] Loaded pre-trained parameters from {args.params_file}")
    else:
        print("[Phase 1] Optimizing QAOA variational parameters locally on exact statevector simulator...")
    dual = mgr.run_dual_stage(
        q,
        scenario=sc,
        reps=pretrained["reps"] if pretrained else args.reps,
        seed=args.seed,
        maxiter=args.maxiter,
        restarts=3,
        shots=args.shots,
        qbraid_api_key=args.api_key,
        qbraid_device_id=None if args.mock_hardware else args.device,
        save_params_path=args.save_params,
        optimal_theta=pretrained.get("optimal_theta") if pretrained else None,
        optimal_gamma=pretrained.get("optimal_gamma") if pretrained else None,
        optimal_beta=pretrained.get("optimal_beta") if pretrained else None,
    )

    sim, hw, comp = dual.sim_result, dual.hw_result, dual.comparison_metrics
    print(f"  Simulator Expect E : {sim['expectation']:.6f}  |  Optimizer nfev: {sim['nfev']}")
    print(f"  Trained theta      : {[round(x, 4) for x in dual.trained_parameters['optimal_theta']]}")
    print(f"  Simulator Cost     : {comp['sim_cost']:.4f}  |  Feasible: {comp['sim_feasible']}")

    print(f"\n[Phase 2] Bound circuit submitted to {dual.execution_backend} (optimizer bypassed, nfev=0)...")
    print(f"  Device     : {hw.get('device_id', dual.execution_backend)}")
    print(f"  Job ID     : {hw.get('job_id', 'local_emulator')}")
    print(f"  Depth      : {hw.get('depth', 0)}  |  HW Valid-sample frac: {hw['valid_sample_frac']:.1%}  |  HW P(ground): {hw['p_ground']:.4f}")
    print(f"  Energy Gap : {comp['sim_hw_energy_gap']:+.6f}  |  Fidelity: {comp['distribution_fidelity']:.4f}  |  Bitstring Overlap: {comp['bitstring_overlap']:.4f}\n")

    side_rows = dual.to_side_by_side_rows(scenario_name=sc["name"], seed=args.seed)
    all_rows = list(baseline_rows)
    for r in side_rows:
        stage_label = "QAOA Simulator" if r["stage"] == "simulator_training" else f"QAOA qBraid ({r['backend']})"
        stage_paths = sim["paths"] if r["stage"] == "simulator_training" else hw["paths"]
        ev_extra = (
            evaluate(sc["G"], sc["flows"], stage_paths, q.lnorm)
            if stage_paths is not None
            else {"avg_latency": float("nan"), "worst_latency": float("nan"), "max_util": float("nan"), "total_cost": float("nan"), "feasible": False}
        )
        all_rows.append({
            "scenario": sc["name"],
            "seed": args.seed,
            "n_flows": len(sc["flows"]),
            "solver": stage_label,
            "hop_count": compute_hop_counts(stage_paths)["avg_hops"],
            "time_s": r["time_s"],
            "no_valid_sample": stage_paths is None,
            **ev_extra,
        })

    cols = ["solver", "avg_latency", "worst_latency", "max_util", "total_cost", "feasible", "time_s"]
    df = pd.DataFrame(all_rows)
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))

    print("\nSide-by-Side Dual-Stage Summary:")
    print(pd.DataFrame(side_rows).to_string(index=False))

    if args.save_csv:
        pd.DataFrame(side_rows).to_csv(args.save_csv, index=False)
        print(f"\nSaved side-by-side comparison CSV to {args.save_csv}")

    if sim["paths"] is not None:
        print("\nSimulator Optimal Routing Plan:")
        for i, ((s, t, d), p) in enumerate(zip(sc["flows"], sim["paths"])):
            print(f"  Flow {i} ({s} -> {t}, demand {d}): {' -> '.join(map(str, p))}")

    if hw["paths"] is not None:
        print(f"\nqBraid Routing Plan ({dual.execution_backend}):")
        for i, ((s, t, d), p) in enumerate(zip(sc["flows"], hw["paths"])):
            print(f"  Flow {i} ({s} -> {t}, demand {d}): {' -> '.join(map(str, p))}")


if __name__ == "__main__":
    main()
