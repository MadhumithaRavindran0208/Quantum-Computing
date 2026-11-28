"""Stage 1 (classical): topology, flows, failure injection, candidate paths."""
import itertools, random
import networkx as nx

# (u, v, propagation latency ms, capacity units). Fixed 8-router mesh (ring + chords).
EDGES = [(0,1,2,10),(1,2,2,12),(2,3,2,10),(3,4,2,12),(4,5,2,10),(5,6,2,12),(6,7,2,10),
         (7,0,2,12),(1,5,3,8),(2,6,3,8),(0,4,4,15),(3,7,4,15)]

def edge_key(u, v):
    return (u, v) if u < v else (v, u)

def path_edges(path):
    return [edge_key(a, b) for a, b in zip(path, path[1:])]

def make_topology():
    G = nx.Graph()
    for u, v, lat, cap in EDGES:
        G.add_edge(u, v, lat=lat, cap=cap)
    return G

def make_flows(G, n, seed, dmin=2, dmax=5):
    """n distinct (src, dst, demand) flows, reproducible from seed."""
    rng, seen, flows = random.Random(seed), set(), []
    while len(flows) < n:
        s, t = rng.sample(list(G), 2)
        if (s, t) not in seen:
            seen.add((s, t)); flows.append((s, t, float(rng.randint(dmin, dmax))))
    return flows

def candidate_paths(G, flows, k):
    """k loop-free lowest-latency paths per flow (fewer if the graph has fewer)."""
    return [list(itertools.islice(nx.shortest_simple_paths(G, s, t, weight="lat"), k))
            for s, t, _ in flows]

def build_scenario(name, seed=0, n_flows=4, surge=1.5):
    """Return dict(G, flows, failed). G is the network AFTER the event.
    normal | surge (demands x surge) | failure (busiest link) | multi_failure (2 busiest)."""
    if name not in ("normal", "surge", "failure", "multi_failure"):
        raise ValueError(f"unknown scenario {name}")
    G = make_topology()
    flows = make_flows(G, n_flows, seed)
    if name == "surge":
        flows = [(s, t, d * surge) for s, t, d in flows]
    failed = []
    if name in ("failure", "multi_failure"):
        load = {edge_key(*e): 0.0 for e in G.edges}
        for s, t, d in flows:  # busiest links under plain shortest-path routing
            for e in path_edges(nx.shortest_path(G, s, t, weight="lat")):
                load[e] += d
        want = 1 if name == "failure" else 2
        for e in sorted(load, key=lambda e: -load[e]):
            if len(failed) == want or load[e] == 0:
                break
            H = G.copy(); H.remove_edges_from(failed + [e])
            if nx.is_connected(H):  # keep every flow routable
                failed.append(e)
        G.remove_edges_from(failed)
    return dict(G=G, flows=flows, failed=failed, name=name)
