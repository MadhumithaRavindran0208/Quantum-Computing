"""
Tests for quantumflow.visualizer and Streamlit dashboard (app.py) integration.
CIT – IBM Qiskit Fall Fest 2026
"""

import os
import numpy as np
from quantumflow.network_model import NetworkTopology, build_scenario
from quantumflow.benchmark import run_instance
from quantumflow.evaluator import build_benchmark_result
from quantumflow.visualizer import (
    plot_network_topology,
    plot_convergence_curve,
    plot_quantum_probabilities,
    plot_sim_vs_hw_probabilities,
    plot_metrics_comparison_bars,
    plot_radar_comparison,
)


def test_visualizer_builds_all_charts():
    """Verify all visualizer charts execute cleanly on real run_instance data."""
    sc = build_scenario("failure", seed=0, n_flows=3)
    rows, art = run_instance(sc, k=2, reps=1, seed=0, maxiter=15, restarts=1, backend="ansatz", shots=128)

    # 1. Default NetworkTopology object
    fig_default = plot_network_topology(NetworkTopology.create_8node_mesh())
    assert len(fig_default.data) > 0

    # 2. Failure scenario NetworkX graph + plan list + flows + failed_links
    fig_plan = plot_network_topology(
        topology=sc["G"],
        routes=art["plans"]["QAOA"],
        flows=sc["flows"],
        failed_links=sc["failed"],
        title="QAOA Failure Reroute",
    )
    assert len(fig_plan.data) > len(fig_default.data)

    # 3. Benchmark comparison bar & radar charts
    bench_res = build_benchmark_result(rows, scenario_name=sc["name"])
    fig_bars = plot_metrics_comparison_bars(bench_res)
    fig_radar = plot_radar_comparison(bench_res)
    assert len(fig_bars.data) == 3
    assert len(fig_radar.data) == len(rows)

    # 4. QAOA convergence & quantum probabilities
    qa = art["qaoa"]
    fig_conv = plot_convergence_curve(qa.history)
    top_idx = np.argsort(qa.probabilities)[::-1][:10]
    top_tuples = [
        (format(int(i), f"0{qa.num_qubits}b"), float(qa.probabilities[i]), float(qa.all_energies[i]))
        for i in top_idx
    ]
    fig_prob = plot_quantum_probabilities(top_tuples)
    assert len(fig_conv.data) == 1
    assert len(fig_prob.data) == 1

    # 5. Simulator vs Hardware dual-stage bar chart
    fig_dual = plot_sim_vs_hw_probabilities(qa.probabilities, qa.probabilities * 0.9 + 0.1 / len(qa.probabilities), energies=qa.all_energies)
    assert len(fig_dual.data) == 2


def test_streamlit_app_renders_and_executes():
    """Verify app.py starts cleanly and executes Run All Solvers without errors."""
    from streamlit.testing.v1 import AppTest

    app_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app.py"))
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial render raised exception: {at.exception}"

    # Configure small instance (2 flows, 2 paths = 4 qubits) and click Run All Solvers
    at.sidebar.slider[0].set_value(2)   # n_flows
    at.sidebar.slider[1].set_value(2)   # k_paths
    at.sidebar.slider[2].set_value(1)   # reps
    at.sidebar.slider[3].set_value(25)  # maxiter
    at.sidebar.slider[4].set_value(1)   # restarts
    at.sidebar.button[0].click()
    at.run()
    assert not at.exception, f"Solver execution in app.py raised exception: {at.exception}"
