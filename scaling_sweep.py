"""Scaling study: QAOA cost vs problem size (normal scenario). python scaling_sweep.py [seeds]"""
import sys, time, pandas as pd
from quantumflow.network import build_scenario
from quantumflow.benchmark import run_instance
seeds, rows = int(sys.argv[1]) if len(sys.argv) > 1 else 3, []
for nf in range(3, 6):
    for seed in range(seeds):
        t = time.time(); r, _ = run_instance(build_scenario("normal", seed, nf), 3, 2, seed, 150, 3)
        rows += [x for x in r if x["solver"] == "QAOA"]; print("flows", nf, "seed", seed, round(time.time() - t), "s", flush=True)
        pd.DataFrame(rows).groupby("n_flows")[["n_qubits", "depth", "nfev", "time_s", "valid_sample_frac",
            "p_ground", "energy_gap"]].mean().round(4).to_csv("results/scaling.csv")
print(pd.read_csv("results/scaling.csv").to_string())
