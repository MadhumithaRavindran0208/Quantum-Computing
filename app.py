"""
Unified QuantumFlow Analytical Dashboard
CIT – IBM Qiskit Fall Fest 2026
Run via: streamlit run app.py
"""

import os
import sys
import threading
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from quantumflow.network_model import (
    NetworkTopology, make_topology, create_topology_by_name, build_scenario, edge_key, path_edges
)
from quantumflow.benchmark import run_instance, SOLVERS
from quantumflow.evaluator import evaluate, build_benchmark_result
from quantumflow.visualizer import (
    plot_network_topology, plot_convergence_curve, plot_quantum_probabilities,
    plot_metrics_comparison_bars, plot_radar_comparison
)

# -----------------------------------------------------------------------------
# Configuration and Styling
# -----------------------------------------------------------------------------
st.set_page_config(page_title="QuantumFlow | IBM Qiskit Rerouting", layout="wide", page_icon="⚛️")

st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 14px;
        margin-bottom: 10px;
    }
    .metric-val { font-size: 22px; font-weight: 700; color: #38BDF8; }
    .metric-lbl { font-size: 11px; text-transform: uppercase; color: #94A3B8; }
    .qiskit-badge {
        background: linear-gradient(90deg, #6929C4 0%, #1192E8 100%);
        color: white; padding: 4px 8px; border-radius: 4px; font-size: 11px; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

st.title("⚛️ QuantumFlow: QAOA Adaptive Network Rerouting Engine")
st.caption("CIT – IBM Qiskit Fall Fest 2026 | Unified Hybrid Quantum-Classical Platform. Exact Statevector, Finite-Shot, and IBM Quantum Hardware.")

# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<span class='qiskit-badge'>IBM Qiskit Fall Fest 2026</span>", unsafe_allow_html=True)
    st.header("1. Experiment Configuration")
    topo_choice = st.selectbox(
        "Network Topology",
        [
            "8-Router Mesh",
            "NSFNet (14-Node US Backbone)",
            "Bottleneck Diamond (6-Node)",
            "6-Node Congestion Mesh (A-F)",
            "Grid 3x3 (9-Node)",
        ],
        index=0,
    )
    scen = st.selectbox(
        "Scenario",
        ["normal", "surge", "failure", "multi_failure", "scenario_normal", "scenario_surge", "scenario_nsfnet"],
        index=0,
    )
    n_flows = st.slider("Concurrent Traffic Flows", min_value=2, max_value=5, value=4)
    k_paths = st.slider("Candidate Paths per Flow (k)", min_value=2, max_value=4, value=3)
    seed = st.number_input("Reproducibility Master Seed", min_value=0, max_value=9999, value=2)

    st.header("2. Quantum Solver Parameters")
    backend_choice = st.selectbox("QAOA Circuit Backend", ["Qiskit QAOAAnsatz", "Custom Parameterized QAOA"], index=0)
    backend_key = "ansatz" if "Ansatz" in backend_choice else "custom"
    reps = st.slider("Circuit Depth p (Layers)", min_value=1, max_value=4, value=3)
    maxiter = st.slider("Max Optimizer Iterations / Restart", min_value=25, max_value=200, value=100)
    restarts = st.slider("Randomized Optimizer Restarts", min_value=1, max_value=4, value=2)
    shots = st.select_slider("Measurement Shots", options=[512, 1024, 2048, 4096, 8192], value=2048)

    n_qubits = n_flows * k_paths
    over_limit = n_qubits > 20
    st.caption(f"Estimated Qubits: {n_qubits} (Limit: 20)" + (" ⚠️ Over statevector limit!" if over_limit else ""))
    run_btn = st.button("🚀 Run All Solvers", type="primary", disabled=over_limit, width="stretch")

    with st.expander("☁️ IBM Quantum Cloud (Open Plan)"):
        ibm_token = st.text_input("IBM Quantum API Token", type="password", help="Leave blank to use saved QiskitRuntimeService credentials or IBM_QUANTUM_TOKEN env var.")
        ibm_backend = st.text_input("Backend name (optional)", placeholder="auto: least_busy real QPU")
        ibm_btn = st.button("Sample QAOA on IBM QPU", disabled=over_limit, width="stretch")


# Big-stack execution wrapper to prevent thread stack overflows
def execute_with_expanded_stack(fn, *args):
    """Run Qiskit solver safely on platforms requiring larger thread stacks."""
    result = {}
    for size in (256 * 1024 * 1024, 64 * 1024 * 1024, 16 * 1024 * 1024, 0):
        try:
            threading.stack_size(size)
            break
        except ValueError:
            continue

    def _runner():
        try:
            result["v"] = fn(*args)
        except Exception as exc:
            result["err"] = exc

    t = threading.Thread(target=_runner)
    t.start()
    t.join()
    threading.stack_size(0)
    if "err" in result:
        raise result["err"]
    return result["v"]


if run_btn:
    with st.spinner("Executing QAOA and Classical Baselines..."):
        sc = build_scenario(scen, seed=int(seed), n_flows=n_flows, topology_name=topo_choice)
        rows, artifacts = execute_with_expanded_stack(
            run_instance,
            sc,
            k_paths,
            reps,
            int(seed),
            maxiter,
            restarts,
            backend_key,
            shots
        )
        st.session_state.update(rows=rows, artifacts=artifacts, sc=sc, ibm_res=None)
    st.success("Optimization and comparative evaluation completed!")

if ibm_btn:
    with st.spinner("Optimizing locally and submitting job to IBM Quantum Hardware..."):
        try:
            from quantumflow.qaoa import run_qaoa_ibm

            sc_obj = st.session_state.get("sc") if "rows" in st.session_state else build_scenario(scen, int(seed), n_flows, topology_name=topo_choice)
            if "rows" not in st.session_state or sc_obj["name"] != scen or len(sc_obj["flows"]) != n_flows:
                sc_obj = build_scenario(scen, int(seed), n_flows, topology_name=topo_choice)
                rows, artifacts = execute_with_expanded_stack(
                    run_instance,
                    sc_obj,
                    k_paths,
                    reps,
                    int(seed),
                    maxiter,
                    restarts,
                    backend_key,
                    shots
                )
                st.session_state.update(rows=rows, artifacts=artifacts, sc=sc_obj)
            else:
                rows, artifacts = st.session_state["rows"], st.session_state["artifacts"]

            sim_qa = artifacts.get("qaoa_dict") or artifacts.get("qaoa")
            ibm = execute_with_expanded_stack(
                lambda: run_qaoa_ibm(
                    artifacts["qubo"], reps=reps, seed=int(seed), shots=shots,
                    token=ibm_token or None, backend_name=ibm_backend or None,
                    sim_result=sim_qa,
                )
            )
            ibm_label = f"QAOA (IBM: {ibm['backend_name']})"
            ibm_row = dict(scenario=sc_obj["name"], seed=int(seed), n_flows=len(sc_obj["flows"]),
                           solver=ibm_label, time_s=ibm["time_s"])
            if ibm["paths"] is None:
                ibm_row.update(feasible=False, no_valid_sample=True)
            else:
                ibm_row.update(evaluate(sc_obj["G"], sc_obj["flows"], ibm["paths"], artifacts["qubo"].lnorm), no_valid_sample=False)
            rows = [r for r in rows if not r["solver"].startswith("QAOA (IBM:")] + [ibm_row]
            artifacts["plans"][ibm_label] = ibm["paths"]
            st.session_state.update(rows=rows, artifacts=artifacts, ibm_res=ibm)
            st.success(f"Sampled on IBM Quantum QPU: {ibm['backend_name']}")
        except ImportError as exc:
            st.error(f"Missing IBM Quantum Runtime dependency (`qiskit-ibm-runtime`): {exc}. Run `pip install -r requirements.txt`.")
        except Exception as exc:
            st.error(f"IBM Quantum execution failed: {exc}")


# -----------------------------------------------------------------------------
# Main Visual Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🌐 Topology & Rerouting",
    "📊 Scientific Metrics",
    "⚛️ QAOA Quantum Internals",
    "📁 Saved Benchmark Data",
    "📜 Mathematical Formulation"
])

if "rows" not in st.session_state:
    with tab1:
        st.info("Configure your experiment settings in the sidebar and click **Run All Solvers** to execute.")
        # Show selected topology using quantumflow.visualizer
        default_topo = create_topology_by_name(topo_choice)
        fig_init = plot_network_topology(default_topo, title=f"{default_topo.name} Topology", height=460)
        st.plotly_chart(fig_init, width="stretch")

else:
    rows = st.session_state["rows"]
    artifacts = st.session_state["artifacts"]
    sc = st.session_state["sc"]
    df = pd.DataFrame(rows).set_index("solver")
    all_solvers = list(artifacts["plans"].keys())

    # TAB 1: Topology & Rerouting
    with tab1:
        st.subheader("Network Routing Plan Visualization")
        col_ctrl, col_info = st.columns([3, 1])

        with col_ctrl:
            selected_solver = st.radio("Display Routing Plan of Solver:", all_solvers, horizontal=True, index=len(all_solvers) - 1)
            plan = artifacts["plans"].get(selected_solver)

            if plan is None:
                st.warning(f"{selected_solver} returned no valid routing plan for this run.")
            else:
                fig_topo = plot_network_topology(
                    topology=sc.get("topology", sc["G"]),
                    routes=plan,
                    flows=sc["flows"],
                    failed_links=sc["failed"],
                    title=f"Routing Plan — {selected_solver} ({sc['name'].upper()})",
                    height=480,
                )
                st.plotly_chart(fig_topo, width="stretch")

        with col_info:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-lbl'>Scenario</div>
                <div class='metric-val'>{sc['name'].upper()}</div>
            </div>
            <div class='metric-card'>
                <div class='metric-lbl'>Failed Links</div>
                <div class='metric-val' style='color: {"#FF1744" if sc["failed"] else "#10B981"};'>
                    {len(sc['failed'])}
                </div>
            </div>
            """, unsafe_allow_html=True)
            if sc["failed"]:
                st.caption(f"Severed: {sc['failed']}")

        st.markdown("#### Selected Flow Paths")
        if plan is not None:
            flow_table = []
            for i, ((s, t, d), p) in enumerate(zip(sc["flows"], plan)):
                path_str = " ➔ ".join([f"R{node}" for node in p])
                flow_table.append({
                    "Flow": f"Flow {i+1}",
                    "Source ➔ Destination": f"R{s} ➔ R{t}",
                    "Demand": f"{d:.1f} Gbps",
                    "Assigned Path": path_str
                })
            st.dataframe(pd.DataFrame(flow_table), width="stretch", hide_index=True)

    # TAB 2: Scientific Metrics
    with tab2:
        st.subheader("Comparative Benchmark Table")
        st.dataframe(df.style.format({
            "avg_latency": "{:.2f} ms",
            "worst_latency": "{:.2f} ms",
            "max_util": "{:.1%}",
            "mean_util": "{:.1%}",
            "util_variance": "{:.4f}",
            "total_cost": "{:.3f}",
            "time_s": "{:.4f} s",
            "feasible": "{}",
            "overloaded_links": "{}"
        }), width="stretch")

        bench_res = build_benchmark_result(rows, scenario_name=sc["name"])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_metrics_comparison_bars(bench_res), width="stretch")

        with c2:
            st.plotly_chart(plot_radar_comparison(bench_res), width="stretch")

        metric_cols = ["avg_latency", "worst_latency", "max_util", "mean_util", "util_variance", "total_cost"]
        sel_metric = st.selectbox("Inspect Individual Metric Across Solvers:", metric_cols, index=5)
        st.plotly_chart(
            go.Figure(go.Bar(x=df.index, y=df[sel_metric], marker_color="#38BDF8")).update_layout(
                title=f"Solver Comparison — {sel_metric}",
                height=300,
                plot_bgcolor="#0B132B",
                paper_bgcolor="#0B132B",
                font=dict(color="#CBD5E1"),
            ),
            width="stretch",
        )
        st.caption("QAOA `time_s` includes all randomized optimizer restarts and statevector evaluations; classical baselines take < 20 ms at this scale.")

    # TAB 3: QAOA Quantum Internals
    with tab3:
        st.subheader("QAOA Optimization & Circuit Telemetry")
        qa = artifacts["qaoa"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Qubits", qa.num_qubits)
        k2.metric("Circuit Depth", qa.circuit_depth)
        k3.metric("Energy Evaluations", qa.nfev)
        k4.metric("Valid-Shot Fraction", f"{qa.valid_sample_frac:.1%}")

        e_min = float(qa.all_energies.min()) if qa.all_energies is not None else float(qa.best_energy)
        e_mean = float(qa.all_energies.mean()) if qa.all_energies is not None else float(qa.expected_energy)
        st.write(
            f"**P(Ground State):** `{qa.p_ground:.4f}` | "
            f"**Energy Gap:** `{qa.energy_gap:.4f}` | "
            f"**QAOA <H_C>:** `{qa.expected_energy:.4f}` | "
            f"**Exact Minimum:** `{e_min:.4f}` | "
            f"**Uniform-State Mean:** `{e_mean:.4f}` | "
            f"**Time:** `{qa.execution_time_s:.3f}s`"
        )

        col_conv, col_prob = st.columns(2)
        with col_conv:
            if qa.history:
                st.plotly_chart(
                    plot_convergence_curve(qa.history, title="Variational Energy Convergence (<H_C>)"),
                    width="stretch",
                )

        with col_prob:
            top_indices = np.argsort(qa.probabilities)[::-1][:10]
            all_e = qa.all_energies if qa.all_energies is not None else np.zeros(2 ** qa.num_qubits)
            top_tuples = [
                (format(int(idx), f"0{qa.num_qubits}b"), float(qa.probabilities[idx]), float(all_e[idx]))
                for idx in top_indices
            ]
            st.plotly_chart(plot_quantum_probabilities(top_tuples, max_states=10), width="stretch")

        with st.expander("🔬 Inspect QAOA Circuit Composition & Gate Telemetry"):
            gc = qa.gate_counts or {}
            g_cols = st.columns(4)
            g_cols[0].metric("2-Qubit Entangling Gates", qa.two_qubit_gate_count)
            g_cols[1].metric("Hadamard (H)", gc.get("h", 0))
            g_cols[2].metric("RZ Rotations", gc.get("rz", 0))
            g_cols[3].metric("RX Mixer Gates", gc.get("rx", 0))
            if qa.circuit is not None:
                st.code(str(qa.circuit.draw(output="text")), language="text")

        if st.session_state.get("ibm_res"):
            ibm = st.session_state["ibm_res"]
            st.divider()
            st.subheader(f"☁️ IBM Quantum Hardware Run (`{ibm['backend_name']}`)")
            ic = st.columns(4)
            ic[0].metric("Job ID", ibm["job_id"][:12] + "…")
            ic[1].metric("ISA Depth", ibm["depth"])
            ic[2].metric("Valid-Sample Fraction", f"{ibm['valid_sample_frac']:.1%}")
            ic[3].metric("P(Ground State)", f"{ibm['p_ground']:.4f}")
            st.caption(f"Full Job ID: `{ibm['job_id']}` | Backend: `{ibm['backend_name']}` | Time: {ibm['time_s']:.2f}s")

    # TAB 4: Saved Benchmark Data
    with tab4:
        st.subheader("Historical & Multi-Seed Benchmark Results")
        for fname in ["summary.csv", "scaling.csv", "benchmark.csv"]:
            p = os.path.join("results", fname)
            if os.path.exists(p):
                st.markdown(f"**{fname}**")
                st.dataframe(pd.read_csv(p), width="stretch")

    # TAB 5: Mathematical Formulation
    with tab5:
        st.subheader("Mathematical Formulation & Scientific Modeling")
        st.markdown(r"""
        ### Unified QUBO Objective Function
        $$H(x) = \sum_{f,p} \frac{l_{f,p}}{l_{\max}} x_{f,p} + \lambda_1 \sum_{f} \left(\sum_{p \in P_f} x_{f,p} - 1\right)^2 + \mu \sum_{e \in E} \left(\frac{U_e(x)}{C_e}\right)^2 + \lambda_2 \sum_{e \in E} \text{OverloadPenalty}_e(x)$$

        - **Linear Routing Delay:** Normalized path latency $w_{f,p} = l_{f,p} / l_{\max}$.
        - **Exactly-One-Path Constraint ($\lambda_1$):** Hard one-hot constraint across candidate paths.
        - **Quadratic Congestion ($\mu$):** Exact in binary variables without auxiliary slack qubits:
          $$\left(U_e(x)\right)^2 = \sum_{i: e \in p_i} d_i^2 x_i + 2 \sum_{i < j: e \in p_i \cap p_j} d_i d_j x_i x_j$$
        - **Pairwise Overload Penalty ($\lambda_2$):** Penalizes any pair of concurrent flows whose joint demand exceeds link capacity ($d_i + d_j > C_e$).

        ### Pauli-Z Ising Mapping
        Using $x_i = \frac{I - Z_i}{2}$, the QUBO is mapped to an exact Ising spin Hamiltonian:
        $$H_C = \sum_{i} h_i Z_i + \sum_{i < j} J_{ij} Z_i Z_j + E_{\text{offset}} I$$
        Satisfying $\langle x | H_C | x \rangle = E_{\text{QUBO}}(x)$ for all computational basis states.
        """)
