"""Classical baselines: Dijkstra, congestion-aware greedy, exact MILP (candidate-path form)."""
from collections import defaultdict
import numpy as np
import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from .network import edge_key, path_edges
from .qubo import path_lat, LAM2, MU

def dijkstra(G, flows):
    return [nx.shortest_path(G, s, t, weight="lat") for s, t, _ in flows]

def greedy(G, flows):
    """Sequential (largest demand first); link weight rises with load, jumps if residual < demand."""
    load, out = defaultdict(float), [None] * len(flows)
    for i in sorted(range(len(flows)), key=lambda i: -flows[i][2]):
        s, t, d = flows[i]
        def w(a, b, attr):
            e = edge_key(a, b)
            return attr["lat"] * (1 + load[e] / attr["cap"]) + (1000 if attr["cap"] - load[e] < d else 0)
        out[i] = nx.shortest_path(G, s, t, weight=w)
        for e in path_edges(out[i]):
            load[e] += d
    return out

def milp_solver(G, flows, paths, lnorm):
    """Exact MILP over the same candidate paths. Objective: latency + MU*max_util + LAM2*overload
    (linear; min-max utilisation stands in for the quadratic term). Capacity is soft via slack."""
    vs = [(f, p) for f, ps in enumerate(paths) for p in range(len(ps))]
    n, edges = len(vs), sorted(tuple(sorted(e)) for e in G.edges)
    m = len(edges)                      # variables: x (n) | slack_e (m) | z (1)
    c = np.r_[[path_lat(G, paths[f][p]) / lnorm for f, p in vs],
              [LAM2 / G.edges[e]["cap"] for e in edges], MU]
    A_eq = np.zeros((len(flows), n + m + 1)); A_cap = np.zeros((m, n + m + 1)); A_z = np.zeros((m, n + m + 1))
    for i, (f, p) in enumerate(vs):
        A_eq[f, i] = 1
        for e in path_edges(paths[f][p]):
            r = edges.index(e)
            A_cap[r, i] += flows[f][2]; A_z[r, i] += flows[f][2] / G.edges[e]["cap"]
    for r, e in enumerate(edges):
        A_cap[r, n + r] = -1
    A_z[:, -1] = -1
    cons = [LinearConstraint(A_eq, 1, 1),
            LinearConstraint(A_cap, -np.inf, [G.edges[e]["cap"] for e in edges]),
            LinearConstraint(A_z, -np.inf, 0)]
    res = milp(c, constraints=cons, integrality=np.r_[np.ones(n), np.zeros(m + 1)],
               bounds=Bounds(0, np.r_[np.ones(n), np.full(m + 1, np.inf)]))
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")
    return [paths[f][max(range(len(paths[f])), key=lambda p: res.x[vs.index((f, p))])]
            for f in range(len(flows))]
