"""CLI: python run_benchmark.py --seeds 5 --flows 4 --k 3 --reps 2 [--scaling]"""
import argparse, pandas as pd
from quantumflow.network import build_scenario
from quantumflow.benchmark import run_instance

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--flows", type=int, default=4)
ap.add_argument("--k", type=int, default=3); ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--maxiter", type=int, default=150); ap.add_argument("--restarts", type=int, default=3)
ap.add_argument("--scaling", action="store_true", help="also sweep flows 3..6 (normal scenario)")
a = ap.parse_args()

rows = []
for scen in ["normal", "surge", "failure", "multi_failure"]:
    for seed in range(a.seeds):
        r, _ = run_instance(build_scenario(scen, seed, a.flows), a.k, a.reps, seed, a.maxiter, a.restarts)
        rows += r; print(scen, seed, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv("results/benchmark.csv", index=False)
cols = ["avg_latency", "worst_latency", "max_util", "util_variance", "total_cost", "feasible", "time_s"]
summ = df.groupby(["scenario", "solver"], sort=False)[cols].mean(numeric_only=True).round(3)
summ.to_csv("results/summary.csv"); print(summ.to_string())
if a.scaling:
    rows = []
    for nf in range(3, 7):
        for seed in range(a.seeds):
            r, _ = run_instance(build_scenario("normal", seed, nf), a.k, a.reps, seed, a.maxiter, a.restarts)
            rows += [x for x in r if x["solver"] == "QAOA"]; print("scaling", nf, seed, flush=True)
    sc = pd.DataFrame(rows).groupby("n_flows")[["n_qubits", "depth", "nfev", "time_s", "valid_sample_frac",
                                               "p_ground", "energy_gap"]].mean().round(4)
    sc.to_csv("results/scaling.csv"); print(sc.to_string())
