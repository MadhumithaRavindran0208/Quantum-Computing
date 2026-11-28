"""Run QuantumFlow on qBraid (cloud QPU or qBraid simulator).

Examples:
    py run_qbraid.py --list-devices --api-key YOUR_QBRAID_KEY
    py run_qbraid.py --scenario failure --flows 3 --k 3 --device qbraid:qbraid:sim:qir-sv
    py run_qbraid.py --scenario normal --flows 3 --k 3 --device rigetti:rigetti:qpu:cepheus-1-108q --api-key YOUR_QBRAID_KEY
"""
import argparse
import os
import pandas as pd
from quantumflow.network import build_scenario
from quantumflow.benchmark import run_instance
from quantumflow.qaoa import run_qaoa_qbraid
from quantumflow.metrics import evaluate

def main():
    ap = argparse.ArgumentParser(description="Run QuantumFlow QAOA on qBraid")
    ap.add_argument("--list-devices", action="store_true", help="List available qBraid devices and exit")
    ap.add_argument("--scenario", default="normal", choices=["normal", "surge", "failure", "multi_failure"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flows", type=int, default=3)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--maxiter", type=int, default=100)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--api-key", default=os.environ.get("QBRAID_API_KEY"))
    ap.add_argument("--device", default="qbraid:qbraid:sim:qir-sv", help="qBraid device ID")
    args = ap.parse_args()

    if args.list_devices:
        from qbraid.runtime import QbraidProvider
        provider = QbraidProvider(api_key=args.api_key) if args.api_key else QbraidProvider()
        for d in provider.get_devices():
            print(f"{d.id:42s} | {d.name:28s} | {d.status}")
        return

    sc = build_scenario(args.scenario, args.seed, args.flows)
    rows, art = run_instance(sc, k=args.k, reps=args.reps, seed=args.seed, maxiter=args.maxiter, restarts=3)

    print(f"Optimised locally; submitting QAOA circuit to qBraid ({args.device})...")
    qb = run_qaoa_qbraid(
        art["qubo"], reps=args.reps, seed=args.seed, shots=args.shots,
        api_key=args.api_key, device_id=args.device, sim_result=art["qaoa"],
    )

    qb_row = dict(scenario=sc["name"], seed=args.seed, n_flows=len(sc["flows"]),
                  solver=f"QAOA (qBraid: {qb['device_id']})", time_s=qb["time_s"])
    if qb["paths"] is None:
        qb_row.update(feasible=False, no_valid_sample=True)
    else:
        qb_row.update(evaluate(sc["G"], sc["flows"], qb["paths"], art["qubo"].lnorm), no_valid_sample=False)
    rows.append(qb_row)

    print(f"\nqBraid Device : {qb['device_id']}")
    print(f"qBraid Job ID : {qb['job_id']}")
    print(f"Depth         : {qb['depth']}  |  Valid-sample frac: {qb['valid_sample_frac']:.1%}  |  P(ground): {qb['p_ground']:.4f}\n")

    cols = ["solver", "avg_latency", "worst_latency", "max_util", "total_cost", "feasible", "time_s"]
    df = pd.DataFrame(rows)
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))

    if qb["paths"] is not None:
        print("\nqBraid routing plan:")
        for i, ((s, t, d), p) in enumerate(zip(sc["flows"], qb["paths"])):
            print(f"  Flow {i} ({s} -> {t}, demand {d}): {' -> '.join(map(str, p))}")

if __name__ == "__main__":
    main()
