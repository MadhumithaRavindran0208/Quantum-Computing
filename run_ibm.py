"""Run QuantumFlow on a real IBM Quantum backend (Open Plan / Qiskit Runtime).

Example:
    py run_ibm.py --scenario normal --flows 3 --k 3 --token YOUR_IBM_TOKEN
    set IBM_QUANTUM_TOKEN=YOUR_IBM_TOKEN && py run_ibm.py --scenario failure
"""
import argparse
import os
import pandas as pd
from quantumflow.network import build_scenario
from quantumflow.benchmark import run_instance
from quantumflow.qaoa import run_qaoa_ibm
from quantumflow.metrics import evaluate

def main():
    ap = argparse.ArgumentParser(description="Run QuantumFlow QAOA on IBM Quantum hardware")
    ap.add_argument("--scenario", default="normal", choices=["normal", "surge", "failure", "multi_failure"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flows", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--maxiter", type=int, default=100)
    ap.add_argument("--shots", type=int, default=2048)
    ap.add_argument("--token", default=os.environ.get("IBM_QUANTUM_TOKEN"))
    ap.add_argument("--channel", default=None, help="Optional IBM channel (e.g. ibm_quantum_platform or ibm_cloud)")
    ap.add_argument("--instance", default=None, help="Optional IBM Cloud CRN / instance")
    ap.add_argument("--backend", default=None, help="Backend name (defaults to least_busy real QPU)")
    args = ap.parse_args()

    sc = build_scenario(args.scenario, args.seed, args.flows)
    rows, art = run_instance(sc, k=args.k, reps=args.reps, seed=args.seed, maxiter=args.maxiter, restarts=3)

    print("Optimised locally; submitting compiled QAOA circuit to IBM Quantum...")
    ibm = run_qaoa_ibm(
        art["qubo"], reps=args.reps, seed=args.seed, shots=args.shots,
        token=args.token, channel=args.channel, instance=args.instance,
        backend_name=args.backend, sim_result=art["qaoa"],
    )

    ibm_row = dict(scenario=sc["name"], seed=args.seed, n_flows=len(sc["flows"]),
                   solver=f"QAOA (IBM: {ibm['backend_name']})", time_s=ibm["time_s"])
    if ibm["paths"] is None:
        ibm_row.update(feasible=False, no_valid_sample=True)
    else:
        ibm_row.update(evaluate(sc["G"], sc["flows"], ibm["paths"], art["qubo"].lnorm), no_valid_sample=False)
    rows.append(ibm_row)

    print(f"\nIBM Backend : {ibm['backend_name']}")
    print(f"IBM Job ID  : {ibm['job_id']}")
    print(f"ISA Depth   : {ibm['depth']}  |  Valid-sample frac: {ibm['valid_sample_frac']:.1%}  |  P(ground): {ibm['p_ground']:.4f}\n")

    cols = ["solver", "avg_latency", "worst_latency", "max_util", "total_cost", "feasible", "time_s"]
    df = pd.DataFrame(rows)
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))

    if ibm["paths"] is not None:
        print("\nIBM QPU routing plan:")
        for i, ((s, t, d), p) in enumerate(zip(sc["flows"], ibm["paths"])):
            print(f"  Flow {i} ({s} -> {t}, demand {d}): {' -> '.join(map(str, p))}")

if __name__ == "__main__":
    main()
