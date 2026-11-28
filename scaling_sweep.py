"""
Dedicated Qubit Scaling Sweep for QuantumFlow.
CIT – IBM Qiskit Fall Fest 2026

Usage:
    python scaling_sweep.py [seeds] [backend]
"""

import sys
import os
import time
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from quantumflow.network_model import build_scenario
from quantumflow.benchmark import run_instance


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    backend = sys.argv[2] if len(sys.argv) > 2 else "ansatz"

    os.makedirs("results", exist_ok=True)
    print(f"Running scaling sweep with {seeds} seeds using backend '{backend}'...")

    rows = []
    for nf in range(3, 6):
        for seed in range(seeds):
            t0 = time.time()
            r, _ = run_instance(
                sc=build_scenario("normal", seed=seed, n_flows=nf),
                k=3,
                reps=2,
                seed=seed,
                maxiter=120,
                restarts=2,
                backend=backend
            )
            rows += [x for x in r if x["solver"] == "QAOA"]
            dt = round(time.time() - t0, 1)
            print(f"Flows {nf} | Seed {seed} | {dt}s", flush=True)

    df = pd.DataFrame(rows)
    cols = ["n_qubits", "depth", "two_qubit_gates", "nfev", "time_s", "valid_sample_frac", "p_ground", "energy_gap"]
    summary = df.groupby("n_flows")[cols].mean().round(4)
    summary.to_csv("results/scaling.csv")
    print("\nSCALING SWEEP RESULTS:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
