"""Common evaluator: every solver's routing plan is scored by the same function."""
import numpy as np
from .network import path_edges
from .qubo import MU, LAM2

def evaluate(G, flows, paths, lnorm, mu=MU, lam2=LAM2):
    load = {tuple(sorted(e)): 0.0 for e in G.edges}
    for (_, _, d), p in zip(flows, paths):
        for e in path_edges(p):
            load[e] += d
    u = {e: load[e] / G.edges[e]["cap"] for e in load}
    used = np.array([x for x in u.values() if x > 0])
    # Delay model (assumption): per-link delay = latency * (1 + utilisation).
    delay = [sum(G.edges[e]["lat"] * (1 + u[e]) for e in path_edges(p)) for p in paths]
    prop = [sum(G.edges[e]["lat"] for e in path_edges(p)) for p in paths]
    over = int(sum(x > 1 + 1e-9 for x in u.values()))
    return dict(
        avg_latency=float(np.mean(delay)), worst_latency=float(np.max(delay)),
        max_util=float(used.max()), mean_util=float(used.mean()),
        util_variance=float(used.var()), overloaded_links=over, feasible=over == 0,
        total_cost=float(sum(prop) / lnorm + mu * sum(x * x for x in u.values())
                         + lam2 * sum(max(0, x - 1) for x in u.values())))
