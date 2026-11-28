# QuantumFlow

Quantum optimisation (QAOA, IBM Qiskit) for adaptive multi-flow network rerouting, benchmarked against classical routing.
Based on `QuantumFlow_Complete_Proposal.docx` (CIT – IBM Qiskit Fall Fest 2026).

> **Scope note.** All quantum results come from exact classical **statevector simulation**. No real quantum hardware was used and **no quantum advantage is claimed** (the proposal itself says so). Numbers below are measured from the files in `results/`, not estimated.

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q tests            # 6 tests, ~2 s
python run_benchmark.py --seeds 5    # writes results/benchmark.csv, summary.csv  (~3 min)
python scaling_sweep.py 3            # writes results/scaling.csv                 (~3 min)
streamlit run app.py                 # interactive dashboard
```
Tested with: Python 3.12, qiskit 2.6.2, qiskit-optimization 0.7.0, scipy 1.18.1, networkx 3.7, streamlit 1.67.0, plotly 7.2.0.

## How it works (maps to proposal §3)
| Stage | File | What it does |
|---|---|---|
| 1 Network state + candidate paths | `quantumflow/network.py` | 8-router, 12-link mesh (NetworkX; latency ms, capacity units). Seeded random flows. Failure injection. `k` loop-free lowest-latency paths per flow via `shortest_simple_paths`. |
| 2 QUBO → Ising | `quantumflow/qubo.py`, `qaoa.to_ising` | One binary variable per (flow, path) → `n = flows × k` qubits. QUBO converted with `qiskit_optimization.QuadraticProgram.to_ising()`. |
| 3 QAOA loop | `quantumflow/qaoa.py` | Qiskit `QAOAAnsatz` (p layers) + SciPy **COBYLA**, 3 random restarts, exact `Statevector`. |
| 4 Decode + validate | `qaoa.py`, `metrics.py` | 2048 samples; keep lowest-energy sample with exactly one path per flow; score with the common evaluator. |
| Baselines | `quantumflow/baselines.py` | Dijkstra, congestion-aware greedy, MILP (`scipy.optimize.milp`). Plus brute-force exact QUBO optimum as ground truth. |
| Runner | `quantumflow/benchmark.py`, `run_benchmark.py`, `scaling_sweep.py` | Same topology, flows and failures for every solver. |
| Dashboard | `app.py` | Topology viewer (link utilisation colours, failed links), metrics table/charts, QAOA convergence + top bitstrings, saved benchmark tables. |

**Scenarios** (`build_scenario`): `normal`; `surge` (all demands ×1.5); `failure` (busiest link under shortest-path routing is removed, only if the graph stays connected); `multi_failure` (two busiest links). All solvers solve the network *after* the event.

**QUBO** (`qubo.py`): `E(x) = Σ w·x + μ Σₑ (Uₑ/Cₑ)² + λ₂ · #overloaded-pairs + λ₁ Σ_f (Σₚ x − 1)²`, with `λ₁=3, λ₂=3, μ=0.5`, `w` = path latency / max candidate latency. The Ising Hamiltonian is checked to reproduce QUBO energies exactly (`test_ising_matches_qubo`).

**Metrics** (`metrics.py`, applied identically to every solver): avg / worst latency, max & mean utilisation, utilisation variance, total cost, overloaded-link count, feasibility, wall-clock time.

## Design decisions and deviations from the proposal (read these)
1. **Capacity penalty.** The proposal writes `λ₂ Σₑ max(0, Uₑ−Cₑ)²`. That is not quadratic in binary variables (it needs slack qubits), so it cannot be a QUBO as written. I used the exact-quadratic load term `μ Σ (U/C)²` plus a pairwise penalty for two flows that together exceed a link's capacity. The pairwise rule is exact for two-flow overloads but only approximate for 3+ flows; true feasibility is therefore **checked in Stage 4**, not guaranteed by the QUBO.
2. **Delay model (assumption).** Per-link delay = `latency × (1 + utilisation)`. This is a simple stand-in, not a queueing model. "Latency" in results uses it.
3. **MILP objective.** MILP is exact for its *own* linear objective (latency + μ·max-utilisation + capacity slack) over the same candidate paths; it cannot express the quadratic term. So it is not the exact optimum of the QUBO. For that, `Exact (QUBO brute force)` enumerates all 2ⁿ bitstrings and is the ground truth for QAOA's gap.
4. **Candidate-path restriction.** All path-based solvers (QAOA, MILP, brute force) pick from the same `k=3` paths per flow. Dijkstra and Greedy search the full graph.
5. **Qubit cap.** `MAX_QUBITS = 20` (dense 2ⁿ energy table); the UI blocks larger settings.
6. **Streamlit thread stack.** Qiskit segfaulted inside Streamlit's default script thread (crash located in `SparsePauliOp.simplify`). `app.py` runs solvers in a thread with a 256 MB stack, which fixed it in the headless test. Root cause was inferred from the crash location and the fix, not investigated further.
7. **Not an Aer run.** Aer is installed but unused; `qiskit.quantum_info.Statevector` is used (diagonal cost ⇒ ⟨H⟩ = Σ|amp|²·E).

## Results (measured)
Main benchmark: 4 flows × k=3 = **12 qubits**, QAOA p=2, COBYLA ≤150 iters × 3 restarts, **5 seeds per scenario** (`results/benchmark.csv`). Means over seeds; lower is better except `feasible` (fraction of seeds with no overloaded link).

| Scenario | Solver | Avg latency | Worst latency | Max util | Util variance | Total cost | Feasible | Time (s) |
|---|---|---|---|---|---|---|---|---|
| normal | Dijkstra | 4.695 | 6.942 | 0.550 | 0.015 | 1.903 | 1.0 | 0.000 |
| | Greedy | 4.665 | 6.888 | 0.557 | 0.014 | 1.940 | 1.0 | 0.000 |
| | MILP | 4.695 | 6.942 | 0.550 | 0.015 | 1.903 | 1.0 | 0.010 |
| | Exact (QUBO) | 4.664 | 6.898 | 0.510 | 0.012 | 1.901 | 1.0 | 0.000 |
| | **QAOA** | 4.917 | 7.580 | 0.510 | 0.012 | 1.997 | 1.0 | 7.050 |
| surge | Dijkstra | 5.368 | 8.012 | 0.825 | 0.034 | 2.388 | 0.8 | 0.000 |
| | Greedy | 5.353 | 7.685 | 0.715 | 0.020 | 2.452 | 1.0 | 0.000 |
| | MILP | 5.384 | 7.985 | 0.765 | 0.029 | 2.357 | 1.0 | 0.010 |
| | Exact (QUBO) | 5.272 | 7.970 | 0.735 | 0.026 | 2.297 | 1.0 | 0.000 |
| | **QAOA** | 6.374 | 10.158 | 0.825 | 0.034 | 2.910 | 0.8 | 7.333 |
| failure | Dijkstra | 7.632 | 12.437 | 0.685 | 0.026 | 2.915 | 1.0 | 0.000 |
| | Greedy | 7.492 | 11.925 | 0.628 | 0.025 | 2.938 | 1.0 | 0.000 |
| | MILP | 7.284 | 11.738 | 0.540 | 0.009 | 2.735 | 1.0 | 0.009 |
| | Exact (QUBO) | 7.284 | 11.738 | 0.540 | 0.009 | 2.735 | 1.0 | 0.000 |
| | **QAOA** | 7.595 | 12.377 | 0.620 | 0.024 | 2.844 | 1.0 | 8.449 |
| multi_failure | Dijkstra | 9.000 | 13.143 | 0.810 | 0.045 | 2.978 | 1.0 | 0.000 |
| | Greedy | 8.615 | 12.163 | 0.748 | 0.036 | 2.959 | 1.0 | 0.000 |
| | MILP | 8.683 | 12.655 | 0.688 | 0.019 | 2.924 | 1.0 | 0.009 |
| | Exact (QUBO) | 8.553 | 12.530 | 0.648 | 0.021 | 2.813 | 1.0 | 0.000 |
| | **QAOA** | 8.612 | 12.450 | 0.642 | 0.027 | 2.840 | 1.0 | 8.903 |

QAOA diagnostics (means over the 5 seeds): valid-sample fraction 6.6–13.1 %; probability of the exact ground state 0.6 %–8.2 %; every run produced a valid sample (0 of 20 failed); QAOA's final total cost equalled the exact optimum's in 14 of 20 runs.

Scaling (`results/scaling.csv`, normal scenario, p=2, 3 seeds): 

| Flows | Qubits | Circuit depth | Cost evaluations | QAOA time (s) | P(ground state) | Energy gap |
|---|---|---|---|---|---|---|
| 3 | 9 | 67 | 450 | 3.08 | 0.156 | 0.000 |
| 4 | 12 | 87 | 450 | 7.23 | 0.130 | 0.000 |
| 5 | 15 | 108 | 428 | 35.63 | 0.002 | 0.011 |

**What the data supports**
- On `normal` and `surge`, QAOA did **not** beat the classical baselines; in `surge` it was clearly worse (mean total cost 2.910 vs 2.297 exact).
- On `failure` and `multi_failure`, QAOA's mean total cost was lower than Dijkstra's and Greedy's and above the exact QUBO optimum. With 5 seeds and no significance test this is an observation, not a proven result.
- Simulation time grows steeply with qubits (3.1 s → 7.2 s → 35.6 s for 9 → 12 → 15 qubits); the ground-state probability fell sharply at 15 qubits with the same fixed p=2 and iteration budget.

## Limitations
- One fixed 8-node topology; small flow counts (3–5); 5 seeds (main) / 3 seeds (scaling). No statistical tests.
- 6 flows (18 qubits) was **not run** (estimated to take minutes per run; not measured). Scaling beyond 15 qubits is therefore unverified.
- No hyperparameter tuning (λ₁, λ₂, μ, p, optimiser) and no noise or hardware runs; "execution time" is simulator time and not comparable with hardware time.
- Wall-clock for QAOA includes all restarts; classical solver times are near-zero at this size, so timing says nothing about large networks.
- `Greedy`/`Dijkstra` search the whole graph whereas path-based solvers are limited to k=3 candidates.

## Tests (`tests/test_core.py`, 6 passing)
Ising ↔ QUBO energy equality; brute-force ground state is a valid one-path-per-flow plan; failure scenarios keep the graph connected and remove the right number of links; all baselines return source→destination paths; QAOA expectation beats the uniform-superposition mean; qubit cap enforced. The Streamlit app was smoke-tested headlessly (`streamlit.testing`) for `normal`, `multi_failure`; visual appearance in a browser was **not** inspected.

## Project log
1. Read the proposal; set up env (Qiskit 2.6.2 stack).
2. Built network, QUBO, metrics, baselines, QAOA modules; verified Ising == QUBO.
3. Added tests, benchmark runner/CLI; ran 4 scenarios × 5 seeds.
4. Built dashboard; found and fixed the Streamlit-thread segfault (decision 6).
5. Scaling sweep limited to ≤15 qubits after a 5-minute-call timeout on a larger run.
6. Documented results and deviations (this file).

## Files
```
app.py  run_benchmark.py  scaling_sweep.py  requirements.txt  README.md
quantumflow/{network,qubo,qaoa,baselines,metrics,benchmark}.py
tests/test_core.py   results/{benchmark,summary,scaling}.csv
```
