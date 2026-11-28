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
from quantumflow.benchmark import run_instance, SOLVERS


def parse_args():
    parser = argparse.ArgumentParser(description="QuantumFlow Unified Benchmark Suite")
    parser.add_argument("--seeds", type=int, default=5, help="Number of independent random seeds")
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
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 80)
    print(" QUANTUMFLOW: Unified Hybrid Quantum-Classical Network Rerouting Engine")
    print(" CIT – IBM Qiskit Fall Fest 2026")
    print(f" Backend: {args.backend} | Reps: {args.reps} | Seeds: {args.seeds} | Flows: {args.flows}")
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
                shots=args.shots
            )
            all_rows.extend(rows)
            dt = time.perf_counter() - t_s
            print(f"  [Seed {s}] Finished in {dt:.2f}s ({len(rows)} solver evaluations)")

    # Save detailed benchmark CSV
    df = pd.DataFrame(all_rows)
    bench_path = os.path.join(args.output_dir, "benchmark.csv")
    df.to_csv(bench_path, index=False)
    print(f"\nDetailed benchmark results saved to: {bench_path}")

    # Compute and display aggregated summary table
    cols = ["avg_latency", "worst_latency", "max_util", "util_variance", "total_cost", "feasible", "time_s"]
    summary = df.groupby(["scenario", "solver"], sort=False)[cols].mean(numeric_only=True).round(3)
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
