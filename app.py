"""QuantumFlow dashboard: streamlit run app.py"""
import os, threading
import numpy as np, pandas as pd, networkx as nx
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
import streamlit as st
from quantumflow.network import build_scenario, make_topology, path_edges, edge_key
from quantumflow.benchmark import run_instance, SOLVERS
from quantumflow.qaoa import run_qaoa_ibm
from quantumflow.metrics import evaluate

st.set_page_config(page_title="QuantumFlow", layout="wide")
st.title("QuantumFlow: QAOA adaptive network rerouting")
st.caption("Simulated (exact statevector) QAOA vs classical baselines. No quantum advantage is assumed.")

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

def topo_fig(G0, G, flows, plan, failed):
    pos = nx.circular_layout(G0)
    load = {edge_key(*e): 0.0 for e in G0.edges}
    for (_, _, d), p in zip(flows, plan):
        for e in path_edges(p):
            load[e] += d
    fig = go.Figure()
    for u, v in G0.edges:
        e = edge_key(u, v); down = e in failed
        ut = 0 if down else load[e] / G0.edges[e]["cap"]
        col = "#888" if down else sample_colorscale("RdYlGn_r", [min(ut, 1.0)])[0]
        fig.add_trace(go.Scatter(x=[pos[u][0], pos[v][0]], y=[pos[u][1], pos[v][1]], mode="lines",
                      line=dict(color=col, width=2 + 6 * min(ut, 1.2), dash="dot" if down else "solid"),
                      hoverinfo="text", text=f"{e}: " + ("FAILED" if down else f"util {ut:.0%}, load {load[e]:.1f}/{G0.edges[e]['cap']}"),
                      showlegend=False))
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in G0], y=[pos[n][1] for n in G0], mode="markers+text",
                  text=[str(n) for n in G0], textposition="middle center", marker=dict(size=28, color="#1f77b4"),
                  textfont=dict(color="white"), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0), xaxis_visible=False, yaxis_visible=False)
    return fig

tab1, tab2, tab3, tab4 = st.tabs(["Topology & rerouting", "Metrics", "QAOA internals", "Saved benchmark"])
if "rows" not in st.session_state:
    with tab1: st.info("Choose settings in the sidebar and press **Run all solvers**.")
else:
    rows, art, sc = st.session_state["rows"], st.session_state["art"], st.session_state["sc"]
    df = pd.DataFrame(rows).set_index("solver")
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
        cols = ["avg_latency", "worst_latency", "max_util", "mean_util", "util_variance", "total_cost",
                "overloaded_links", "feasible", "time_s"]
        st.dataframe(df[cols].round(4))
        m = st.selectbox("Chart metric", cols[:6], index=5)
        st.plotly_chart(go.Figure(go.Bar(x=df.index, y=df[m])), width="stretch")
        st.caption("QAOA time_s = optimisation + simulation (all restarts); classical times are near zero at this size.")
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
