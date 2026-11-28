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
from quantumflow.qaoa import run_qaoa_ibm
from quantumflow.metrics import evaluate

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
    scen = st.selectbox("Scenario", ["normal", "surge", "failure", "multi_failure"])
    n_flows = st.slider("Flows", 2, 5, 4)
    k = st.slider("Candidate paths per flow (k)", 2, 4, 3)
    reps = st.slider("QAOA layers (p)", 1, 4, 2)
    maxiter = st.slider("COBYLA max iterations / restart", 30, 200, 100)
    seed = st.number_input("Seed", 0, 999, 0)
    n_q = n_flows * k
    st.caption(f"≈ {n_q} qubits (max 20)" + ("  ⚠ over limit" if n_q > 20 else ""))
    go_btn = st.button("Run all solvers", type="primary", disabled=n_q > 20)
    with st.expander("IBM Quantum Cloud (Open Plan)"):
        ibm_token = st.text_input("IBM Quantum API Token", type="password", help="Leave blank to use saved QiskitRuntimeService credentials or IBM_QUANTUM_TOKEN env var.")
        ibm_backend = st.text_input("Backend name (optional)", placeholder="auto: least_busy real QPU")
        ibm_btn = st.button("Sample QAOA on IBM QPU", disabled=n_q > 20)

def big_stack(fn, *a):
    """Qiskit's Rust code segfaulted on Streamlit's default thread stack; run in a larger-stack thread."""
    out = {}
    for size in (256 * 1024 * 1024, 64 * 1024 * 1024, 16 * 1024 * 1024, 0):
        try:
            threading.stack_size(size)
            break
        except ValueError:
            continue
    def _runner():
        try:
            out["v"] = fn(*a)
        except Exception as exc:
            out["err"] = exc
    t = threading.Thread(target=_runner)
    t.start(); t.join()
    threading.stack_size(0)
    if "err" in out:
        raise out["err"]
    return out["v"]

if go_btn:
    with st.spinner("Running solvers..."):
        sc_obj = build_scenario(scen, int(seed), n_flows)
        rows, art = big_stack(run_instance, sc_obj, k, reps, int(seed), maxiter, 3)
        st.session_state.update(rows=rows, art=art, sc=sc_obj, ibm_res=None)

if ibm_btn:
    with st.spinner("Optimising locally and submitting job to IBM Quantum..."):
        sc_obj = st.session_state.get("sc") if "rows" in st.session_state else build_scenario(scen, int(seed), n_flows)
        if "rows" not in st.session_state or sc_obj["name"] != scen or len(sc_obj["flows"]) != n_flows:
            sc_obj = build_scenario(scen, int(seed), n_flows)
            rows, art = big_stack(run_instance, sc_obj, k, reps, int(seed), maxiter, 3)
            st.session_state.update(rows=rows, art=art, sc=sc_obj)
        else:
            rows, art = st.session_state["rows"], st.session_state["art"]
        try:
            ibm = big_stack(
                lambda: run_qaoa_ibm(
                    art["qubo"], reps=reps, seed=int(seed),
                    token=ibm_token or None, backend_name=ibm_backend or None,
                    sim_result=art["qaoa"],
                )
            )
            ibm_label = f"QAOA (IBM: {ibm['backend_name']})"
            ibm_row = dict(scenario=sc_obj["name"], seed=int(seed), n_flows=len(sc_obj["flows"]),
                           solver=ibm_label, time_s=ibm["time_s"])
            if ibm["paths"] is None:
                ibm_row.update(feasible=False, no_valid_sample=True)
            else:
                ibm_row.update(evaluate(sc_obj["G"], sc_obj["flows"], ibm["paths"], art["qubo"].lnorm), no_valid_sample=False)
            rows = [r for r in rows if not r["solver"].startswith("QAOA (IBM:")] + [ibm_row]
            art["plans"][ibm_label] = ibm["paths"]
            st.session_state.update(rows=rows, art=art, ibm_res=ibm)
        except Exception as exc:
            st.error(f"IBM Quantum run failed: {exc}")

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
        solver_choices = list(art["plans"].keys())
        solver = st.radio("Show routing plan of", solver_choices, horizontal=True, index=len(solver_choices) - 1)
        plan = art["plans"][solver]
        if plan is None:
            st.warning("QAOA returned no valid sample for this run.")
        else:
            st.plotly_chart(topo_fig(make_topology(), sc["G"], sc["flows"], plan, set(sc["failed"])), width="stretch")
            st.write(f"Failed links: {sc['failed'] or 'none'}")
            st.dataframe(pd.DataFrame([dict(flow=i, src=s, dst=t, demand=d, path=" → ".join(map(str, p)))
                         for i, ((s, t, d), p) in enumerate(zip(sc["flows"], plan))]), hide_index=True)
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
        qa = art["qaoa"]; r = df.loc["QAOA"]
        c = st.columns(4)
        c[0].metric("Qubits", qa["n_qubits"]); c[1].metric("Circuit depth", qa["depth"])
        c[2].metric("Energy evaluations", qa["nfev"]); c[3].metric("Valid-sample fraction", f"{qa['valid_sample_frac']:.1%}")
        st.write(f"P(ground state) = {qa['p_ground']:.4f}; energy gap of chosen sample vs exact optimum = "
                 f"{r['energy_gap']:.4f}; exact minimum = {qa['E'].min():.4f}; uniform-state mean = {qa['E'].mean():.4f}")
        st.plotly_chart(go.Figure(go.Scatter(y=qa["history"], mode="lines")).update_layout(
            title="Expected energy vs COBYLA evaluation (best restart)", height=300), width="stretch")
        top = np.argsort(qa["probs"])[::-1][:10]
        st.plotly_chart(go.Figure(go.Bar(x=[format(int(i), f"0{qa['n_qubits']}b") for i in top],
                        y=qa["probs"][top])).update_layout(title="Top-10 bitstrings (q_{n-1}…q_0)", height=300),
                        width="stretch")
        if st.session_state.get("ibm_res"):
            ibm = st.session_state["ibm_res"]
            st.divider()
            st.subheader(f"IBM Quantum Hardware Run (`{ibm['backend_name']}`)")
            ic = st.columns(4)
            ic[0].metric("Job ID", ibm["job_id"][:12] + "…")
            ic[1].metric("ISA Depth", ibm["depth"])
            ic[2].metric("Valid-sample frac", f"{ibm['valid_sample_frac']:.1%}")
            ic[3].metric("P(ground state)", f"{ibm['p_ground']:.4f}")
            st.caption(f"Full Job ID: `{ibm['job_id']}` | Backend: `{ibm['backend_name']}` | Time: {ibm['time_s']:.2f}s")
with tab4:
    for f in ["summary", "scaling"]:
        p = f"results/{f}.csv"
        if os.path.exists(p):
            st.subheader(f"{f}.csv"); st.dataframe(pd.read_csv(p))
