"""
Interactive Plotly Visualization Suite for QuantumFlow.
Stage 6 & Visualisation: Network topology graph, link congestion heatmaps,
flow path overlays, QAOA convergence curves, and comparative metric charts.
"""

from typing import Dict, List, Tuple, Optional, Any
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from quantumflow.network_model import NetworkTopology, Link
from quantumflow.candidate_paths import PathCandidate
from quantumflow.evaluator import BenchmarkResult, SolutionMetrics


# Distinct color palette for multi-flow route overlay
FLOW_COLORS = [
    "#00D2FF",  # Bright Cyan
    "#FF007F",  # Vivid Magenta
    "#00FF87",  # Neon Green
    "#FFB800",  # Amber Gold
    "#9D00FF",  # Purple
    "#FF4D4D",  # Coral Red
    "#3A86FF",  # Royal Blue
    "#8338EC",  # Violet
]


def plot_network_topology(
    topology: NetworkTopology,
    routes: Optional[Dict[int, PathCandidate]] = None,
    title: Optional[str] = None,
    height: int = 580
) -> go.Figure:
    """
    Generate an interactive Plotly graph of the network topology displaying
    nodes, link capacities, dynamic loads, congestion status, and active flow paths.
    """
    fig = go.Figure()

    # Determine link loads if routes are given
    sim_topo = topology.clone()
    if routes is not None:
        flow_path_nodes = {f_id: cand.nodes for f_id, cand in routes.items()}
        # Approximate flow demands if not provided: equal 20M or from path
        sim_topo.reset_loads()
        for f_id, cand in routes.items():
            for i in range(len(cand.nodes) - 1):
                u, v = cand.nodes[i], cand.nodes[i + 1]
                link = sim_topo.get_link(u, v)
                if link and link.active:
                    link.load += 22.0  # nominal default load

    # 1. Draw Inactive / Failed Links first (dashed red/grey)
    for edge_key, link in sim_topo.links.items():
        if not link.active:
            u_node = sim_topo.nodes[link.u]
            v_node = sim_topo.nodes[link.v]
            fig.add_trace(go.Scatter(
                x=[u_node.pos[0], v_node.pos[0]],
                y=[u_node.pos[1], v_node.pos[1]],
                mode="lines",
                line=dict(color="#FF3333", width=3, dash="dot"),
                hoverinfo="text",
                hovertext=f"FAILED LINK: R{link.u} - R{link.v}<br>Capacity: 0 (Severed)<br>Status: INACTIVE",
                showlegend=False
            ))

    # 2. Draw Operational Links (colored by utilization)
    for edge_key, link in sim_topo.links.items():
        if link.active:
            u_node = sim_topo.nodes[link.u]
            v_node = sim_topo.nodes[link.v]
            util = link.utilization
            util_pct = util * 100.0

            # Color mapping
            if util > 1.0:
                color = "#FF1744"  # Overloaded - Vibrant Crimson
                width = 5.5
            elif util > 0.85:
                color = "#FF9100"  # Congested - Amber
                width = 4.5
            elif util > 0.4:
                color = "#00E676"  # Moderate - Light Green
                width = 3.5
            else:
                color = "#4FC3F7"  # Low load - Soft Cyan
                width = 2.5

            hover_text = (
                f"Link: R{link.u} - R{link.v}<br>"
                f"Capacity: {link.capacity:.1f} Mbps<br>"
                f"Load: {link.load:.1f} Mbps<br>"
                f"Utilization: {util_pct:.1f}%<br>"
                f"Base Latency: {link.latency:.1f} ms"
            )

            fig.add_trace(go.Scatter(
                x=[u_node.pos[0], v_node.pos[0]],
                y=[u_node.pos[1], v_node.pos[1]],
                mode="lines",
                line=dict(color=color, width=width),
                hoverinfo="text",
                hovertext=hover_text,
                showlegend=False
            ))

    # 3. Draw Overlaid Flow Paths if routes provided
    if routes is not None:
        for idx, (f_id, cand) in enumerate(routes.items()):
            color = FLOW_COLORS[idx % len(FLOW_COLORS)]
            xs = [sim_topo.nodes[n].pos[0] for n in cand.nodes]
            ys = [sim_topo.nodes[n].pos[1] for n in cand.nodes]

            # Slight offset for multi-flow clarity
            offset = (idx - len(routes) / 2.0) * 0.03
            xs_off = [x + offset for x in xs]
            ys_off = [y + offset for y in ys]

            path_str = "->".join(f"R{n}" for n in cand.nodes)
            fig.add_trace(go.Scatter(
                x=xs_off,
                y=ys_off,
                mode="lines+markers",
                line=dict(color=color, width=3.5, dash="dash"),
                marker=dict(size=7, color=color),
                name=f"Flow {f_id}: [{path_str}] ({cand.total_latency:.1f}ms)",
                hoverinfo="text",
                hovertext=f"Flow {f_id} Route<br>Path: {path_str}<br>Latency: {cand.total_latency:.1f} ms"
            ))

    # 4. Draw Nodes (Routers)
    node_x = [n.pos[0] for n in sim_topo.nodes.values()]
    node_y = [n.pos[1] for n in sim_topo.nodes.values()]
    node_text = [n.name for n in sim_topo.nodes.values()]
    node_ids = [f"R{n.node_id}" for n in sim_topo.nodes.values()]

    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        marker=dict(
            size=26,
            color="#1E293B",
            line=dict(color="#38BDF8", width=2.5)
        ),
        text=node_ids,
        textposition="middle center",
        textfont=dict(color="#FFFFFF", size=11, family="monospace", weight="bold"),
        hoverinfo="text",
        hovertext=node_text,
        name="Routers"
    ))

    chart_title = title if title else f"{topology.name} Topology"
    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=16, color="#E2E8F0")),
        showlegend=True if routes is not None else False,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#CBD5E1")
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#0B132B",
        paper_bgcolor="#0B132B",
        height=height,
        margin=dict(l=20, r=20, t=50, b=50)
    )

    return fig


def plot_convergence_curve(energy_history: List[float], title: str = "QAOA Energy Convergence") -> go.Figure:
    """
    Plot variational expectation value progression during classical optimizer iterations.
    """
    fig = go.Figure()
    iters = list(range(1, len(energy_history) + 1))

    fig.add_trace(go.Scatter(
        x=iters,
        y=energy_history,
        mode="lines+markers",
        line=dict(color="#38BDF8", width=2.5),
        marker=dict(size=4, color="#F43F5E"),
        name="<H_C> Expectation Value"
    ))

    # Min energy line
    min_energy = min(energy_history) if energy_history else 0.0
    fig.add_hline(
        y=min_energy,
        line_dash="dot",
        line_color="#10B981",
        annotation_text=f"Minimum Energy: {min_energy:.2f}",
        annotation_position="bottom right",
        annotation_font_color="#10B981"
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#E2E8F0")),
        xaxis=dict(title="Classical Optimizer Iteration", color="#94A3B8", gridcolor="#1E293B"),
        yaxis=dict(title="Variational Cost <H_C>", color="#94A3B8", gridcolor="#1E293B"),
        plot_bgcolor="#0B132B",
        paper_bgcolor="#0B132B",
        height=360,
        margin=dict(l=40, r=30, t=40, b=40)
    )
    return fig


def plot_quantum_probabilities(
    top_bitstrings: List[Tuple[str, float, float]],
    max_states: int = 10
) -> go.Figure:
    """
    Plot probability distribution of top sampled quantum bitstrings.
    """
    displayed = top_bitstrings[:max_states]
    bitstrings = [f"|{item[0]}>" for item in displayed]
    probs = [item[1] * 100.0 for item in displayed]
    energies = [item[2] for item in displayed]

    # Lowest energy state gets distinct color
    min_e = min(energies) if energies else 0.0
    colors = ["#10B981" if abs(e - min_e) < 1e-4 else "#6366F1" for e in energies]

    fig = go.Figure(go.Bar(
        x=bitstrings,
        y=probs,
        marker_color=colors,
        text=[f"{p:.1f}%<br>(E={e:.1f})" for p, e in zip(probs, energies)],
        textposition="outside",
        textfont=dict(color="#CBD5E1", size=10)
    ))

    fig.update_layout(
        title=dict(text=f"Top Sampled Quantum States (Green = Minimum Energy)", font=dict(size=14, color="#E2E8F0")),
        xaxis=dict(title="Basis State |x>", color="#94A3B8", tickangle=-30),
        yaxis=dict(title="Measurement Probability (%)", color="#94A3B8", gridcolor="#1E293B"),
        plot_bgcolor="#0B132B",
        paper_bgcolor="#0B132B",
        height=380,
        margin=dict(l=40, r=30, t=40, b=50)
    )
    return fig


def plot_metrics_comparison_bars(benchmark: BenchmarkResult) -> go.Figure:
    """
    Side-by-side comparative bar chart across all algorithms for Latency,
    Peak Congestion, and Approximation Ratio.
    """
    algos = list(benchmark.metrics.keys())
    latencies = [benchmark.metrics[a].avg_latency for a in algos]
    peak_congs = [benchmark.metrics[a].peak_congestion * 100.0 for a in algos]
    approx_ratios = [benchmark.metrics[a].approximation_ratio for a in algos]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Avg Latency (ms)",
        x=algos,
        y=latencies,
        marker_color="#38BDF8"
    ))

    fig.add_trace(go.Bar(
        name="Peak Link Util (%)",
        x=algos,
        y=peak_congs,
        marker_color="#F59E0B"
    ))

    fig.add_trace(go.Bar(
        name="Approx Ratio (x MILP)",
        x=algos,
        y=[r * 20.0 for r in approx_ratios],  # Scaled for visibility
        marker_color="#8B5CF6",
        text=[f"{r:.3f}x" for r in approx_ratios],
        textposition="outside"
    ))

    fig.update_layout(
        title=dict(text="Comparative Performance Metrics Across Routing Solvers", font=dict(size=15, color="#E2E8F0")),
        barmode="group",
        plot_bgcolor="#0B132B",
        paper_bgcolor="#0B132B",
        xaxis=dict(color="#94A3B8"),
        yaxis=dict(color="#94A3B8", gridcolor="#1E293B", title="Metric Values"),
        legend=dict(font=dict(color="#CBD5E1")),
        height=380,
        margin=dict(l=40, r=30, t=40, b=40)
    )
    return fig


def plot_radar_comparison(benchmark: BenchmarkResult) -> go.Figure:
    """
    Radar spider chart comparing multi-dimensional scientific routing scores.
    Scores normalized on a 0-100 scale where 100 is best.
    """
    categories = [
        "Latency Efficiency",
        "Congestion Avoidance",
        "Load Balancing",
        "Capacity Feasibility",
        "Solution Optimality"
    ]

    fig = go.Figure()

    colors = {
        "Dijkstra (Shortest Path)": "#EF4444",
        "Congestion-Aware Heuristic": "#F59E0B",
        "MILP (Exact Optimum)": "#10B981",
    }

    for algo_name, m in benchmark.metrics.items():
        # Compute normalized scores 0-100
        lat_score = max(0.0, 100.0 - m.avg_latency * 1.5)
        cong_score = max(0.0, 100.0 - (m.peak_congestion * 80.0))
        balance_score = max(0.0, 100.0 - (m.utilization_std * 120.0))
        feas_score = float(m.capacity_satisfaction_rate)
        opt_score = max(0.0, 100.0 - m.optimality_gap_percent)

        values = [lat_score, cong_score, balance_score, feas_score, opt_score]
        values.append(values[0])  # close loop

        color = colors.get(algo_name, "#38BDF8")
        if "QAOA" in algo_name:
            color = "#A855F7"

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories + [categories[0]],
            fill="toself",
            name=algo_name,
            line=dict(color=color, width=2)
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], color="#64748B", gridcolor="#1E293B"),
            angularaxis=dict(color="#CBD5E1")
        ),
        title=dict(text="Multi-Dimensional Scientific Benchmark Radar", font=dict(size=15, color="#E2E8F0")),
        plot_bgcolor="#0B132B",
        paper_bgcolor="#0B132B",
        height=420,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(font=dict(color="#CBD5E1"))
    )
    return fig
