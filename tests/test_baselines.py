"""
Tests for Classical Baselines: Dijkstra, Greedy, HiGHS MILP, and Brute Force QUBO.
CIT – IBM Qiskit Fall Fest 2026
"""

import pytest
import numpy as np
from quantumflow.network_model import build_scenario, candidate_paths, path_edges
from quantumflow.qubo_builder import build_qubo
from quantumflow.baselines import dijkstra, greedy, milp_solver, brute_force_qubo
from quantumflow.evaluator import evaluate


def test_classical_baselines_validity():
    sc = build_scenario("normal", seed=0, n_flows=3)
    ps = candidate_paths(sc["G"], sc["flows"], k=3)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    plan_dijk = dijkstra(sc["G"], sc["flows"])
    plan_greedy = greedy(sc["G"], sc["flows"])
    plan_milp = milp_solver(sc["G"], sc["flows"], ps, qubo.lnorm)
    plan_bf, bf_int, bf_e = brute_force_qubo(qubo)

    for name, plan in [("Dijkstra", plan_dijk), ("Greedy", plan_greedy),
                       ("MILP", plan_milp), ("BruteForce", plan_bf)]:
        assert len(plan) == len(sc["flows"])
        for flow, path in zip(sc["flows"], plan):
            assert path[0] == flow[0]
            assert path[-1] == flow[1]
            for u, v in path_edges(path):
                assert sc["G"].has_edge(u, v)

        m = evaluate(sc["G"], sc["flows"], plan, qubo.lnorm)
        assert m["avg_latency"] > 0.0
        assert m["max_util"] >= 0.0
        assert m["total_cost"] > 0.0


def test_brute_force_matches_minimum_of_energy_table():
    sc = build_scenario("normal", seed=42, n_flows=2)
    ps = candidate_paths(sc["G"], sc["flows"], k=2)
    qubo = build_qubo(sc["G"], sc["flows"], ps)

    all_e = qubo.compute_all_energies()
    plan_bf, bf_int, bf_e = brute_force_qubo(qubo)

    # Valid one-hot states
    valid_states = [idx for idx in range(2**qubo.num_variables) if qubo.decode(idx)[1]]
    min_valid_energy = min(all_e[idx] for idx in valid_states)
    assert abs(bf_e - min_valid_energy) < 1e-8
