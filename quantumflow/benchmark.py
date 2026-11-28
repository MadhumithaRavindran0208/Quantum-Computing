"""Run every solver on one scenario with identical inputs; time and score each."""
import time
import numpy as np
from .network import candidate_paths
from .qubo import build_qubo, decode
from .qaoa import run_qaoa
from .baselines import dijkstra, greedy, milp_solver
from .metrics import evaluate

SOLVERS = ["Dijkstra", "Greedy", "MILP", "Exact (QUBO brute force)", "QAOA"]

def run_instance(sc, k=3, reps=2, seed=0, maxiter=150, restarts=3):
    G, flows = sc["G"], sc["flows"]
    t = time.perf_counter(); paths = candidate_paths(G, flows, k); q = build_qubo(G, flows, paths)
    t_pre = time.perf_counter() - t
    plans, times, extra = {}, {}, {}
    for name, fn in [("Dijkstra", lambda: dijkstra(G, flows)), ("Greedy", lambda: greedy(G, flows)),
                     ("MILP", lambda: milp_solver(G, flows, paths, q.lnorm))]:
        t = time.perf_counter(); plans[name] = fn(); times[name] = time.perf_counter() - t
    qa = run_qaoa(q, reps=reps, seed=seed, maxiter=maxiter, restarts=restarts)
    E = qa["E"]; best = int(np.argmin(E))
    t = time.perf_counter(); plans["Exact (QUBO brute force)"] = decode(q, best)[0]
    times["Exact (QUBO brute force)"] = time.perf_counter() - t   # excludes the 2^n energy table (shared with QAOA)
    plans["QAOA"], times["QAOA"] = qa["paths"], qa["time_s"]
    e_opt = E[best]
    extra["QAOA"] = dict(n_qubits=qa["n_qubits"], depth=qa["depth"], nfev=qa["nfev"],
                         valid_sample_frac=qa["valid_sample_frac"], p_ground=qa["p_ground"],
                         energy_gap=(E[qa["chosen"]] - e_opt) / abs(e_opt) if qa["chosen"] is not None else np.nan,
                         qaoa_pre_s=t_pre)
    rows = []
    for name in SOLVERS:
        row = dict(scenario=sc["name"], seed=seed, n_flows=len(flows), solver=name, time_s=times[name])
        if plans[name] is None:          # QAOA found no valid sample
            row.update(feasible=False, no_valid_sample=True)
        else:
            row.update(evaluate(G, flows, plans[name], q.lnorm), no_valid_sample=False)
        row.update(extra.get(name, {}))
        rows.append(row)
    return rows, dict(plans=plans, qaoa=qa, qubo=q, paths=paths)
