"""
Unified Command-Line Benchmarking Suite for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Usage:
    python run_benchmark.py --seeds 5 --flows 4 --k 3 --reps 2 [--scaling] [--backend ansatz]
"""

import argparse
import sys
import os
import time
import pandas as pd

# Ensure package is found
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from quantumflow.network_model import build_scenario
from quantumflow.benchmark import run_instance, run_dual_stage_scenarios_json, SOLVERS


def parse_args():
    parser = argparse.ArgumentParser(description="QuantumFlow Unified Benchmark Suite")
    parser.add_argument("--seeds", type=int, default=3, help="Number of independent random seeds")
    parser.add_argument("--flows", type=int, default=4, help="Number of concurrent traffic flows")
    parser.add_argument("--k", type=int, default=3, help="Candidate paths per flow")
    parser.add_argument("--reps", type=int, default=3, help="QAOA circuit depth p (layers)")
    parser.add_argument("--maxiter", type=int, default=100, help="Optimizer max iterations per restart")
    parser.add_argument("--restarts", type=int, default=2, help="Randomized optimizer restarts")
    parser.add_argument("--backend", choices=["ansatz", "custom"], default="ansatz", help="QAOA circuit backend")
    parser.add_argument("--topology", type=str, default="mesh_8", help="Topology name (mesh_8, diamond, nsfnet, grid_3x3)")
    parser.add_argument("--shots", type=int, default=2048, help="Measurement shots for sampling")
    parser.add_argument("--scenarios", nargs="+", default=["normal", "surge", "failure", "multi_failure"],
                        help="Scenarios to evaluate")
    parser.add_argument("--scenario", type=str, default=None,
                        help="Single scenario override ('all' or normal/surge/failure/multi_failure)")
    parser.add_argument("--scenarios-json", type=str, default="data/scenarios.json",
                        help="JSON scenario suite for dual-stage Simulator vs Hardware benchmarks")
    parser.add_argument("--dual-stage", dest="dual_stage", action="store_true", default=True,
                        help="Include decoupled Phase-1 Simulator vs Phase-2 Hardware comparisons")
    parser.add_argument("--no-dual-stage", dest="dual_stage", action="store_false",
                        help="Skip Phase-2 hardware emulation")
    parser.add_argument("--scaling", action="store_true", help="Also execute flow scaling sweep (3..5 flows)")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for output CSVs")
    args = parser.parse_args()
    if args.scenario is not None:
        if args.scenario.lower() == "all":
            args.scenarios = ["normal", "surge", "failure", "multi_failure"]
        else:
            args.scenarios = [args.scenario]
    return args


def main():
    args = parse_args()
    repo_root = os.path.abspath(os.path.dirname(__file__))
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(repo_root, args.output_dir)
    if args.scenarios_json and not os.path.exists(args.scenarios_json):
        alt_json = os.path.join(repo_root, args.scenarios_json)
        if os.path.exists(alt_json):
            args.scenarios_json = alt_json
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print(" QUANTUMFLOW: Unified Hybrid Quantum-Classical Network Rerouting Engine")
    print(" CIT – IBM Qiskit Fall Fest 2026")
    print(f" Backend: {args.backend} | Reps: {args.reps} | Seeds: {args.seeds} | Dual-Stage: {args.dual_stage}")
    print("=" * 80)

    all_rows = []
    total_start = time.perf_counter()

    for scen in args.scenarios:
        print(f"\n--- Running Scenario: {scen.upper()} ---")
        for s in range(args.seeds):
            t_s = time.perf_counter()
            sc = build_scenario(scen, seed=s, n_flows=args.flows, topology_name=args.topology)
            rows, _ = run_instance(
                sc=sc,
                k=args.k,
                reps=args.reps,
                seed=s,
                maxiter=args.maxiter,
                restarts=args.restarts,
                backend=args.backend,
                shots=args.shots,
                dual_stage=args.dual_stage,
            )
            all_rows.extend(rows)
            dt = time.perf_counter() - t_s
            print(f"  [Seed {s}] Finished in {dt:.2f}s ({len(rows)} solver evaluations)")

    # Include every canonical scenario defined in data/scenarios.json
    if args.scenarios_json and os.path.exists(args.scenarios_json):
        print(f"\n--- Running Canonical Scenarios from {args.scenarios_json} ---")
        json_solver_rows, pair_rows = run_dual_stage_scenarios_json(
            json_path=args.scenarios_json,
            k=args.k,
            reps=args.reps,
            seeds=range(args.seeds),
            maxiter=args.maxiter,
            restarts=args.restarts,
            shots=args.shots,
        )
        all_rows.extend(json_solver_rows)
        dual_df = pd.DataFrame(pair_rows)
        dual_path = os.path.join(args.output_dir, "dual_stage_scenarios.csv")
        dual_df.to_csv(dual_path, index=False)
        print(f"Dual-stage Simulator vs Hardware scenario results saved to: {dual_path}")
        print(dual_df[[
            "scenario_id", "seed", "simulator_output_cost", "hardware_output_cost",
            "simulator_output_hop_count", "hardware_output_hop_count",
            "simulator_output_feasible", "hardware_output_feasible",
            "sim_hw_energy_gap", "distribution_fidelity",
        ]].to_string(index=False))

    # Save detailed benchmark CSV
    df = pd.DataFrame(all_rows)
    bench_path = os.path.join(args.output_dir, "benchmark.csv")
    df.to_csv(bench_path, index=False)
    print(f"\nDetailed benchmark results saved to: {bench_path}")

    # Compute and display aggregated summary table
    candidate_cols = [
        "avg_latency", "worst_latency", "hop_count", "max_util", "util_variance",
        "total_cost", "feasible", "time_s",
        "simulator_output_cost", "simulator_output_latency", "simulator_output_hop_count", "simulator_output_time_s",
        "hardware_output_cost", "hardware_output_latency", "hardware_output_hop_count", "hardware_output_time_s",
        "sim_hw_energy_gap", "distribution_fidelity",
    ]
    cols = [c for c in candidate_cols if c in df.columns]
    summary = df.groupby(["scenario", "solver"], sort=False)[cols].mean(numeric_only=True).round(4)
    sum_path = os.path.join(args.output_dir, "summary.csv")
    summary.to_csv(sum_path)
    print(f"Aggregated summary saved to: {sum_path}\n")
    print("AGGREGATED BENCHMARK SUMMARY (Averaged across seeds):")
    print(summary.to_string())

    # Optional scaling sweep
    if args.scaling:
        print("\n" + "=" * 80)
        print(" EXECUTING QUBIT AND FLOW SCALING SWEEP (3 to 5 flows)")
        print("=" * 80)
        scaling_rows = []
        for nf in range(3, 6):
            for s in range(args.seeds):
                t_s = time.perf_counter()
                sc = build_scenario("normal", seed=s, n_flows=nf)
                r, _ = run_instance(
                    sc=sc,
                    k=args.k,
                    reps=args.reps,
                    seed=s,
                    maxiter=args.maxiter,
                    restarts=args.restarts,
                    backend=args.backend,
                    shots=args.shots
                )
                scaling_rows.extend([x for x in r if x["solver"] == "QAOA"])
                dt = time.perf_counter() - t_s
                print(f"  Flows {nf} | Seed {s} | {dt:.2f}s")

        sc_df = pd.DataFrame(scaling_rows)
        sc_cols = ["n_qubits", "depth", "two_qubit_gates", "nfev", "time_s", "valid_sample_frac", "p_ground", "energy_gap"]
        sc_summary = sc_df.groupby("n_flows")[sc_cols].mean().round(4)
        sc_path = os.path.join(args.output_dir, "scaling.csv")
        sc_summary.to_csv(sc_path)
        print(f"\nScaling sweep saved to: {sc_path}\n")
        print(sc_summary.to_string())

    total_time = time.perf_counter() - total_start
    print(f"\nTotal benchmark execution completed in {total_time:.2f} seconds.")


if __name__ == "__main__":
    main()
