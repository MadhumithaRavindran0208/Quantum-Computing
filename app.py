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
    NetworkTopology, make_topology, build_scenario, edge_key, path_edges
)
from quantumflow.benchmark import run_instance, SOLVERS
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
st.caption("CIT – IBM Qiskit Fall Fest 2026 | Unified Hybrid Quantum-Classical Platform. Exact Statevector & Finite-Shot Simulation.")

# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<span class='qiskit-badge'>IBM Qiskit Fall Fest 2026</span>", unsafe_allow_html=True)
    st.header("1. Experiment Configuration")
    scen = st.selectbox("Scenario", ["normal", "surge", "failure", "multi_failure"], index=0)
    n_flows = st.slider("Concurrent Traffic Flows", min_value=2, max_value=5, value=4)
    k_paths = st.slider("Candidate Paths per Flow (k)", min_value=2, max_value=4, value=3)
    seed = st.number_input("Reproducibility Master Seed", min_value=0, max_value=9999, value=0)

    st.header("2. Quantum Solver Parameters")
    backend_choice = st.selectbox("QAOA Circuit Backend", ["Qiskit QAOAAnsatz", "Custom Parameterized QAOA"], index=0)
    backend_key = "ansatz" if "Ansatz" in backend_choice else "custom"
    reps = st.slider("Circuit Depth p (Layers)", min_value=1, max_value=4, value=2)
    maxiter = st.slider("Max Optimizer Iterations / Restart", min_value=25, max_value=200, value=100)
    restarts = st.slider("Randomized Optimizer Restarts", min_value=1, max_value=4, value=2)
    shots = st.select_slider("Measurement Shots", options=[512, 1024, 2048, 4096, 8192], value=2048)

    n_qubits = n_flows * k_paths
    over_limit = n_qubits > 20
    st.caption(f"Estimated Qubits: {n_qubits} (Limit: 20)" + (" ⚠️ Over statevector limit!" if over_limit else ""))
    run_btn = st.button("🚀 Run All Solvers", type="primary", disabled=over_limit, use_container_width=True)


# Big-stack execution wrapper to prevent thread stack overflows
def execute_with_expanded_stack(fn, *args):
    result = {}
    threading.stack_size(256 * 1024 * 1024)
    t = threading.Thread(target=lambda: result.update(v=fn(*args)))
    t.start()
    t.join()
    threading.stack_size(0)
    return result["v"]


if run_btn:
    with st.spinner("Executing QAOA and Classical Baselines..."):
        sc = build_scenario(scen, seed=int(seed), n_flows=n_flows)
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
        st.session_state.update(rows=rows, artifacts=artifacts, sc=sc)
    st.success("Optimization and comparative evaluation completed!")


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
        # Show default topology
        default_G = make_topology()
        pos = nx.circular_layout(default_G)
        fig_init = go.Figure()
        for u, v in default_G.edges:
            fig_init.add_trace(go.Scatter(
                x=[pos[u][0], pos[v][0]], y=[pos[u][1], pos[v][1]],
                mode="lines", line=dict(color="#38BDF8", width=2), showlegend=False, hoverinfo="text",
                text=f"Link R{u}-R{v} (Cap: {default_G.edges[u,v]['cap']})"
            ))
        fig_init.add_trace(go.Scatter(
            x=[pos[n][0] for n in default_G], y=[pos[n][1] for n in default_G],
            mode="markers+text", text=[f"R{n}" for n in default_G],
            marker=dict(size=26, color="#1E293B", line=dict(color="#38BDF8", width=2)),
            textfont=dict(color="white"), showlegend=False
        ))
        fig_init.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="#0B132B", paper_bgcolor="#0B132B")
        st.plotly_chart(fig_init, use_container_width=True)

else:
    rows = st.session_state["rows"]
    artifacts = st.session_state["artifacts"]
    sc = st.session_state["sc"]
    df = pd.DataFrame(rows).set_index("solver")

    # TAB 1: Topology & Rerouting
    with tab1:
        st.subheader("Network Routing Plan Visualization")
        col_ctrl, col_info = st.columns([3, 1])

        with col_ctrl:
            selected_solver = st.radio("Display Routing Plan of Solver:", SOLVERS, horizontal=True, index=len(SOLVERS) - 1)
            plan = artifacts["plans"][selected_solver]

            if plan is None:
                st.warning(f"{selected_solver} returned no valid routing plan for this run.")
            else:
                # Build network visualizer
                G0 = make_topology()
                pos = nx.circular_layout(G0)
                load = {edge_key(*e): 0.0 for e in G0.edges}
                for (_, _, d), p in zip(sc["flows"], plan):
                    for e in path_edges(p):
                        load[e] += d

                fig_topo = go.Figure()
                # Draw edges
                for u, v in G0.edges:
                    e = edge_key(u, v)
                    is_down = e in sc["failed"]
                    cap = G0.edges[e]["cap"]
                    ut = 0.0 if is_down else load[e] / cap
                    color = "#EF4444" if is_down else ("#FF1744" if ut > 1.0 else ("#F59E0B" if ut > 0.85 else "#10B981"))
                    width = 4 if is_down else 2 + 5 * min(ut, 1.2)

                    fig_topo.add_trace(go.Scatter(
                        x=[pos[u][0], pos[v][0]], y=[pos[u][1], pos[v][1]],
                        mode="lines",
                        line=dict(color=color, width=width, dash="dot" if is_down else "solid"),
                        hoverinfo="text",
                        text=f"Link R{u}-R{v}<br>" + ("SEVERED / FAILED" if is_down else f"Load: {load[e]:.1f}/{cap:.1f} ({ut:.0%})"),
                        showlegend=False
                    ))

                # Draw nodes
                fig_topo.add_trace(go.Scatter(
                    x=[pos[n][0] for n in G0], y=[pos[n][1] for n in G0],
                    mode="markers+text", text=[f"R{n}" for n in G0],
                    marker=dict(size=28, color="#0F172A", line=dict(color="#38BDF8", width=2.5)),
                    textfont=dict(color="white", size=11, family="monospace", weight="bold"),
                    hoverinfo="skip", showlegend=False
                ))

                fig_topo.update_layout(
                    height=450, margin=dict(l=10, r=10, t=20, b=10),
                    plot_bgcolor="#0B132B", paper_bgcolor="#0B132B",
                    xaxis_visible=False, yaxis_visible=False
                )
                st.plotly_chart(fig_topo, use_container_width=True)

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
                flow_table.append({
                    "Flow": f"Flow-{i}",
                    "Source": f"R{s}",
                    "Destination": f"R{t}",
                    "Demand": f"{d:.1f}",
                    "Assigned Path": " → ".join(f"R{n}" for n in p)
                })
            st.dataframe(pd.DataFrame(flow_table), use_container_width=True)

    # TAB 2: Scientific Metrics
    with tab2:
        st.subheader("Rigorous Multi-Metric Evaluation")
        metric_cols = ["avg_latency", "worst_latency", "max_util", "mean_util", "util_variance", "total_cost", "overloaded_links", "feasible", "time_s"]
        display_df = df[metric_cols].copy()
        display_df["max_util"] = display_df["max_util"].apply(lambda v: f"{v*100:.1f}%" if pd.notnull(v) else "N/A")
        display_df["mean_util"] = display_df["mean_util"].apply(lambda v: f"{v*100:.1f}%" if pd.notnull(v) else "N/A")
        st.dataframe(display_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Total Routing Cost by Solver")
            st.plotly_chart(go.Figure(go.Bar(
                x=df.index, y=df["total_cost"],
                marker_color=["#EF4444", "#F59E0B", "#10B981", "#6366F1", "#A855F7"]
            )).update_layout(height=340, plot_bgcolor="#0B132B", paper_bgcolor="#0B132B", font=dict(color="#CBD5E1")), use_container_width=True)

        with c2:
            st.markdown("#### Peak Link Utilization (%)")
            st.plotly_chart(go.Figure(go.Bar(
                x=df.index, y=df["max_util"] * 100.0,
                marker_color="#38BDF8"
            )).update_layout(height=340, plot_bgcolor="#0B132B", paper_bgcolor="#0B132B", font=dict(color="#CBD5E1")), use_container_width=True)

    # TAB 3: QAOA Quantum Internals
    with tab3:
        st.subheader("QAOA Optimization & Circuit Telemetry")
        qa = artifacts["qaoa"]
        q_row = df.loc["QAOA"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Qubits", qa.num_qubits)
        k2.metric("Circuit Depth", qa.circuit_depth)
        k3.metric("Energy Evaluations", qa.nfev)
        k4.metric("Valid-Shot Fraction", f"{qa.valid_sample_frac:.1%}")

        st.write(f"**P(Ground State):** `{qa.p_ground:.4f}` | **Energy Gap to Exact QUBO Optimum:** `{qa.energy_gap:.4f}` | **Execution Time:** `{qa.execution_time_s:.3f}s`")

        col_conv, col_prob = st.columns(2)
        with col_conv:
            st.markdown("#### Variational Energy Convergence")
            if qa.history:
                st.plotly_chart(go.Figure(go.Scatter(y=qa.history, mode="lines+markers", line=dict(color="#38BDF8"))).update_layout(
                    xaxis_title="Classical Evaluation", yaxis_title="Expected Energy <H_C>",
                    height=320, plot_bgcolor="#0B132B", paper_bgcolor="#0B132B", font=dict(color="#CBD5E1")
                ), use_container_width=True)

        with col_prob:
            st.markdown("#### Top-10 Computational Basis Probabilities")
            top_indices = np.argsort(qa.probabilities)[::-1][:10]
            top_bits = [format(int(idx), f"0{qa.num_qubits}b") for idx in top_indices]
            top_probs = qa.probabilities[top_indices] * 100.0
            st.plotly_chart(go.Figure(go.Bar(x=[f"|{b}>" for b in top_bits], y=top_probs, marker_color="#A855F7")).update_layout(
                xaxis_title="Basis State |x>", yaxis_title="Probability (%)",
                height=320, plot_bgcolor="#0B132B", paper_bgcolor="#0B132B", font=dict(color="#CBD5E1")
            ), use_container_width=True)

    # TAB 4: Saved Benchmark Data
    with tab4:
        st.subheader("Historical & Multi-Seed Benchmark Results")
        for fname in ["summary.csv", "scaling.csv", "benchmark.csv"]:
            p = os.path.join("results", fname)
            if os.path.exists(p):
                st.markdown(f"**{fname}**")
                st.dataframe(pd.read_csv(p), use_container_width=True)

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
