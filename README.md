# ⚛️ QUANTUMFLOW: Unified Hybrid Quantum-Classical Network Optimization Engine
## CIT – IBM Qiskit Fall Fest 2026 | Research Platform Integration

[![Python 3.10–3.14](https://img.shields.io/badge/python-3.10--3.14-blue.svg)](https://www.python.org/)
[![IBM Qiskit](https://img.shields.io/badge/qiskit-2.x-6929C4.svg)](https://qiskit.org/)
[![IBM Quantum Runtime](https://img.shields.io/badge/IBM%20Runtime-SamplerV2-052FAD.svg)](https://cloud.ibm.com/quantum)
[![Tests Passing](https://img.shields.io/badge/pytest-47%20passed-10B981.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 Executive Summary

Modern communication networks operate under dynamic traffic fluctuations, localized bottleneck congestion, and unexpected hardware or optical link disruptions. Traditional shortest-path routing mechanisms (such as Dijkstra's algorithm) calculate routes for individual flows in isolation, ignoring coupled link-capacity constraints across concurrent demands.

**QuantumFlow** is a unified, reproducible, hybrid quantum-classical optimization platform designed to solve coupled multi-flow network routing challenges using the **Quantum Approximate Optimisation Algorithm (QAOA)** and **IBM Qiskit**.

This platform unifies the advanced topological modeling and interactive dashboard from the **ZIP implementation** with the rigorous reproducibility, Qiskit `QAOAAnsatz`, multi-start COBYLA, and multi-seed benchmarking framework from the **GitHub repository** , enhanced with direct IBM Quantum Runtime hardware execution through Qiskit and NISQ hardware noise emulation.

---

## 🏗️ Two-Tier Architecture & Module Organization

QuantumFlow features a clean **Two-Tier Architecture** that clearly separates high-level public facades and evaluation scripts from the underlying object-oriented execution engine:

### Tier 1: Public Facades & Quick Entrypoints (Functional API)
Designed for concise interactive research, the step-by-step Jupyter evaluation notebook, and automated cloud runs:
- **`network.py`**: Functional network topology (`make_topology`), dynamic flow generator (`make_flows`), candidate path generator (`candidate_paths`), and scenario builder (`build_scenario`).
- **`qubo.py`**: Concise QUBO matrix formulation (`build_qubo`), state energies (`energies`), decoder (`decode`), and `Qubo` dataclass.
- **`qaoa.py`**: High-level QAOA runner (`run_qaoa`), depolarizing noise channel emulator, and direct IBM Quantum Runtime interface (`run_qaoa_ibm`).
- **`metrics.py`**: Functional evaluator scoring routing plans using the standard physical link delay model $l_e \cdot (1 + U_e/C_e)$, load variance, and overload penalties.
- **`run_benchmark.py`**: Top-level CLI benchmark suite with multi-seed flags and automated CSV generation.
- **`run_ibm.py`**: CLI submission script for real IBM Quantum hardware (Qiskit Runtime SamplerV2).
- **`QuantumFlow_Demo.ipynb`**: Complete end-to-end interactive evaluation notebook.

### Tier 2: Deep Core Implementation Engines (Extensible Framework)
The underlying computational infrastructure powering multi-topology simulations and exact proofs:
- **`network_model.py`**: Full object-oriented graph modeling engine with `NetworkTopology`, `Node`, `Link`, 5 topology presets (Mesh, Diamond, NSFNet, Ring, Grid), dynamic link failures, and telemetry link weights.
- **`qubo_builder.py`**: Extended QUBO compilation engine (`QUBOBuilder` class), sensitivity parameter sweeps ($\lambda_1, \lambda_2, \mu$), and path-edge incidence indexing.
- **`ising.py`**: Dedicated Hamiltonian mapping verifying $x_i = \frac{I - Z_i}{2}$ against Qiskit Optimization `to_ising()` with $\langle x | H_C | x \rangle = E_{\text{QUBO}}(x)$ to $10^{-8}$ precision.
- **`qaoa_backends/`**: Modular pluggable backend hierarchy (`BaseQAOABackend`, `CustomQAOABackend` with explicit gates, `QiskitAnsatzBackend` with transpiled `QAOAAnsatz`).
- **`qaoa_solver.py`**: Backwards-compatible class wrapper preserving legacy `QAOASolver` API.
- **`simulation.py`**: High-performance statevector simulator and finite-shot sampler that strictly preserves shot multiplicity and models NISQ depolarizing noise.
- **`baselines.py`**: Dijkstra, Congestion-Aware Greedy, exact SciPy HiGHS MILP, and brute-force QUBO solvers.
- **`evaluator.py`**: Comprehensive network evaluator (`RoutingEvaluator` and `SolutionMetrics`).
- **`benchmark.py`**: Internal benchmark testing harness function (`run_instance()`).
- **`hardware_interface.py`**: Secure IBM Quantum execution manager with zero-token-leakage.
- **`reproducibility.py`**: Centralized `np.random.SeedSequence` multi-subsystem RNG manager.
- **`visualizer.py`**: Interactive Plotly figure generators.

> [!NOTE]
> **Harness Distinction:** `run_benchmark.py` is the CLI command-line application that accepts command-line arguments and outputs CSV tables. In contrast, `quantumflow/benchmark.py` is the internal Python library module exposing `run_instance()` to evaluate all 5 solvers under identical scenarios.

---

## 🔬 Source Integration Matrix

| Engineering Dimension | Source A (ZIP Archive) | Source B (GitHub Repository) | QuantumFlow Unified Platform |
| :--- | :--- | :--- | :--- |
| **Network Topologies** | NSFNet, Diamond, Ring, Grid | Fixed 8-Router Mesh with Chords | **All 5 Topologies Supported + Telemetry Weights** |
| **Failure Simulation** | Manual link severing & restore | Automated busiest-link severance | **Both Manual & Automated Shortest-Path Bottleneck Severance** |
| **Reproducibility** | Configurable seed | Seeded `Random` & `default_rng` | **Centralized `SeedSequence` Decoupled Multi-RNG System** |
| **QUBO Formulation** | Modular `QUBOBuilder` class | Compact upper-triangular matrix | **Reconciled Slack-Free QUBO with Pairwise Overload & Congestion** |
| **Ising Conversion** | Custom Pauli mapping | `QuadraticProgram.to_ising()` | **Dual Mapping with Automatic `<x\|H_C\|x> == E(x)` Verification** |
| **QAOA Backends** | Custom `QuantumCircuit` | Qiskit `QAOAAnsatz` | **Selectable Dual Backends (`custom` & `ansatz`)** |
| **Optimization** | Single-start COBYLA/SLSQP | Multi-start restarts (3x) | **Multi-Start Restarts + COBYLA / SLSQP / Nelder-Mead** |
| **Simulation** | Exact Statevector | Statevector diagonal product | **Exact Statevector + Finite-Shot + NISQ Noise Emulation** |
| **Baselines** | Dijkstra, Heuristic, MILP | Dijkstra, Greedy, MILP, Brute-Force | **Dijkstra, Greedy, HiGHS MILP, Exact QUBO Brute-Force** |
| **Cloud Execution** | Local only | Cloud experimental branch | **Real IBM Quantum Platform execution with Qiskit Runtime SamplerV2** |
| **User Interface** | Detailed Streamlit/Plotly dashboard | Minimal Streamlit dashboard | **Unified Analytical Dashboard + IBM Cloud QPU Expander** |

---

## 📐 Mathematical Formulation

### 1. Unified QUBO Objective Function
Decision variables $x_{f,p} \in \{0, 1\}$ select exactly one candidate path $p \in P_f$ for flow $f$:

$$H(x) = \sum_{f,p} \frac{l_{f,p}}{l_{\max}} x_{f,p} + \lambda_1 \sum_{f} \left(\sum_{p \in P_f} x_{f,p} - 1\right)^2 + \mu \sum_{e \in E} \left(\frac{U_e(x)}{C_e}\right)^2 + \lambda_2 \sum_{e \in E} \text{OverloadPenalty}_e(x)$$

- **Linear Routing Delay:** Normalized path latency $w_{f,p} = l_{f,p} / l_{\max}$.
- **One-Hot Feasibility ($\lambda_1 = 3.0$):** Hard penalty penalizing 0 or $>1$ paths per flow:
  $$\left(\sum_{p} x_{f,p} - 1\right)^2 = 1 - \sum_p x_{f,p} + 2 \sum_{p < p'} x_{f,p} x_{f,p'}$$
- **Quadratic Congestion ($\mu = 0.5$):** Aggregate link load is $U_e(x) = \sum_{(f,p): e \in p} d_f x_{f,p}$. Expanding:
  $$(U_e(x))^2 = \sum_{i: e \in p_i} d_i^2 x_i + 2 \sum_{i < j: e \in p_i \cap p_j} d_i d_j x_i x_j$$
  Divided by $C_e^2$, this establishes an **exact quantum repulsion** between flows competing for bottleneck links without auxiliary slack qubits.
- **Pairwise Overload Penalty ($\lambda_2 = 3.0$):** Adds $\lambda_2$ to $Q_{ij}$ for any pair of concurrent flows whose combined demand exceeds link bandwidth ($d_i + d_j > C_e$).

### 2. Pauli-Z Ising Mapping
Using $x_i = \frac{I - Z_i}{2}$, the QUBO is mapped to an exact spin Hamiltonian:

$$H_C = \sum_{i=0}^{N-1} h_i Z_i + \sum_{i < j} J_{ij} Z_i Z_j + E_{\text{offset}} I$$

Satisfying $\langle x | H_C | x \rangle = E_{\text{QUBO}}(x)$ across all computational basis states within numerical precision $< 10^{-8}$.

### 3. NISQ Noise Channel & Approximation Ratio
Under physical depolarizing noise channels (inspired by space network research):
$$p_{\text{noisy}}(x) = (1 - \lambda) p(x) + \frac{\lambda}{2^n}$$
QuantumFlow tracks the approximation ratio:
$$\alpha = \frac{E_{\text{worst}} - \langle H \rangle}{E_{\text{worst}} - E_{\min}}$$
to study noise-induced objective degradation under NISQ constraints.

---

## 🚀 Quick Start & Execution

### 1. Installation
QuantumFlow is tested and compatible with **Python 3.10 through 3.14**:

```bash
git clone https://github.com/MadhumithaRavindran0208/Quantum-Computing.git
cd QuantumFlow
pip install -r requirements.txt
```

### 2. Interactive Analytical Dashboard
Launch the interactive Streamlit dashboard:
- **Windows:** Double-click `launch_dashboard.bat` or run:
  ```powershell
  .\launch_dashboard.bat
  ```
- **Linux / macOS:**
  ```bash
  chmod +x launch_dashboard.sh
  ./launch_dashboard.sh
  ```

### 3. Headless Benchmark Suite
Run the comparative benchmarks across Dijkstra, Greedy, HiGHS MILP, Brute-Force, and QAOA:
- **Windows:** Double-click `run_benchmark.bat` or run:
  ```powershell
  python run_benchmark.py --scenario all --seeds 5 --flows 3 --k 3 --reps 2 --maxiter 100
  ```
- **Linux / macOS:**
  ```bash
  chmod +x run_benchmark.sh
  ./run_benchmark.sh
  ```

### 4. Interactive Jupyter Evaluation Notebook
Run the step-by-step notebook:
```bash
jupyter notebook QuantumFlow_Demo.ipynb
```

### 5. Decoupled Dual-Stage Execution: Train on Simulator -> Run on Quantum Hardware
To avoid QPU queue delays and cloud credit burn, QuantumFlow strictly separates classical parameter optimization (**Phase 1**) from bound-circuit QPU sampling (**Phase 2**):
1. **Phase 1 (`train_qaoa_parameters` / `QuantumExecutionManager`)**: Runs multi-start COBYLA optimization locally on exact statevector simulation and exports trained angles (`optimal_gamma`, `optimal_beta`, `optimal_theta`) via `QAOAResult.export_parameters()`.
2. **Phase 2 (`build_bound_circuit` / `run_qaoa_ibm`)**: Binds the trained angles onto a hardware-transpiled circuit with the optimizer bypassed (`nfev = 0`) and samples once on real IBM Quantum hardware or `GenericBackendV2` offline emulation.
3. **Simulation-to-Hardware Gap (`compare_simulator_vs_hardware`)**: Tracks `sim_hw_energy_gap`, `distribution_fidelity`, `bitstring_overlap`, routing cost degradation, hop counts, and feasible shot rates side-by-side.

To sample the optimized circuit on real IBM Quantum QPUs (or test offline with `--mock-hardware`):
```bash
python run_ibm.py --scenario normal --flows 3 --k 3 --token YOUR_IBM_TOKEN --save-csv results/ibm_dual_stage.csv
python run_ibm.py --scenario normal --flows 3 --k 3 --mock-hardware --save-params results/trained_params.json
```
Or set the environment variable:
```bash
set IBM_QUANTUM_TOKEN=YOUR_IBM_TOKEN
python run_ibm.py --scenario failure
```

```

---

## 📂 Repository Structure

```
quantumflow/
├── app.py                          # Unified Streamlit Analytical Dashboard with IBM Cloud Expander
├── run_benchmark.py                # CLI benchmark runner with multi-seed argument parsing
├── run_ibm.py                      # CLI runner for IBM Quantum Runtime (SamplerV2)
├── scaling_sweep.py                # Problem scaling sweep tool (qubit count vs depth)
├── QuantumFlow_Demo.ipynb          # Step-by-step interactive Jupyter / Colab demo notebook
├── launch_dashboard.bat            # Windows dashboard launcher (with dependency check)
├── launch_dashboard.sh             # Linux/macOS dashboard launcher (with dependency check)
├── run_benchmark.bat               # Windows benchmark runner (with dependency check)
├── run_benchmark.sh                # Linux/macOS benchmark runner (with dependency check)
├── requirements.txt                # Version-pinned, cross-platform dependencies
├── .gitignore                      # Git ignore file excluding __pycache__, .pytest_cache
├── README.md                       # Project overview and complete user manual
├── ARCHITECTURE.md                 # System architecture & two-tier design documentation
├── MATHEMATICAL_DERIVATION.md      # Mathematical derivation of QUBO and Ising mappings
│
├── quantumflow/                    # Core Python Package
│   ├── __init__.py                 # Unified package exports
│   ├── network.py                  # Public facade: standard 8-router mesh & scenario builder
│   ├── network_model.py            # Core engine: NetworkTopology class, 5 presets, telemetry links
│   ├── qubo.py                     # Public facade: concise matrix QUBO builder & decoder
│   ├── qubo_builder.py             # Core engine: modular QUBOBuilder class, parameter sweeps
│   ├── qaoa.py                     # Public facade: functional QAOA, NISQ noise, IBM Quantum Runtime runner
│   ├── qaoa_solver.py              # Class wrapper preserving legacy QAOASolver API
│   ├── qaoa_backends/              # Pluggable modular QAOA backends
│   │   ├── __init__.py             # Backend selector factory (get_qaoa_backend)
│   │   ├── common.py               # Abstract BaseQAOABackend & QAOAResult schema
│   │   ├── custom_qaoa.py          # Custom parameterized circuit (RZ, RZZ, RX gates)
│   │   └── qiskit_ansatz.py        # Qiskit QAOAAnsatz with transpile & multi-start restarts
│   ├── ising.py                    # Dual QUBO-to-Ising mapping (algebraic + Qiskit Opt)
│   ├── simulation.py               # Statevector expectation, shot sampling, depolarizing noise
│   ├── baselines.py                # Dijkstra, Congestion-aware Greedy, HiGHS MILP, Brute-force
│   ├── metrics.py                  # Public facade: functional routing plan evaluator
│   ├── evaluator.py                # Core engine: RoutingEvaluator class and multi-metric suite
│   ├── benchmark.py                # Core internal benchmarking harness (run_instance)
│   ├── hardware_interface.py       # IBM Quantum execution manager with zero token leakage
│   ├── reproducibility.py          # Centralized SeedSequence decoupled multi-subsystem RNGs
│   ├── traffic_generator.py        # TrafficFlow dataclass, surge generation, and demand spikes
│   ├── candidate_paths.py          # k-shortest loop-free candidate path generation
│   └── visualizer.py               # Interactive Plotly figures
│
├── tests/                          # 15 Comprehensive Unit & Integration Test Files (47 Passed)
│   ├── test_baselines.py           # Classical solver accuracy & brute-force checks
│   ├── test_candidate_paths.py     # k-shortest simple path generation & failure link pruning
│   ├── test_core.py                # Core integration, one-hot ground state, qubit caps, mock cloud runs
│   ├── test_evaluator.py           # Metric evaluation functions & wrapper checks
│   ├── test_integration.py         # End-to-end benchmark run_instance validation
│   ├── test_ising.py               # Algebraic vs Qiskit Opt Hamiltonian equivalence
│   ├── test_network.py             # Topology graph creation, failure injection & recovery
│   ├── test_nisq_and_cloud.py      # NISQ depolarizing noise, approx ratio, & cloud interoperability
│   ├── test_qaoa.py                # QAOA circuit execution & statevector expectations
│   ├── test_qaoa_backends.py       # Custom vs Ansatz comparison & multi-start improvements
│   ├── test_qubo.py                # Upper-triangular matrix structure & penalty checks
│   ├── test_reproducibility.py     # Deterministic independent RNG stream validation
│   ├── test_simulation.py          # Shot multiplicity & empirical valid-shot fraction checks
│   ├── test_traffic_generator.py   # Traffic generation, surge spikes, and presets
│   └── test_visualizer_and_app.py  # Plotly visualizer charts & live Streamlit AppTest UI suite
│
├── results/                        # Pre-generated experimental benchmark data
│   ├── benchmark.csv               # Raw multi-seed + Dual-Stage Simulator/Hardware rows & cols
│   ├── summary.csv                 # Aggregated metrics by scenario & solver
│   ├── dual_stage_scenarios.csv    # Canonical scenarios.json Simulator vs Hardware comparison table
│   └── scaling.csv                 # Problem scaling study data (9 to 15 qubits)
│
└── data/                           # Pre-defined test scenarios
    └── scenarios.json
```

---

## ⚖️ Engineering Design Decisions & Scope Notes

1. **Slack-Free Capacity Penalty:** Hinge-squared overload penalties $\max(0, U_e - C_e)^2$ are not quadratic in binary variables without auxiliary slack qubits. QuantumFlow uses the exact quadratic congestion term $\mu (U_e / C_e)^2$ paired with an explicit pairwise overload penalty ($\lambda_2$) for concurrent flow pairs exceeding $C_e$, then strictly verifies full feasibility in post-processing.
2. **Physical Delay Proxy Model:** Link delay is evaluated identically across all solvers via `latency * (1 + utilization)` as a deterministic stand-in for queuing congestion.
3. **Candidate-Path Scope vs Full-Graph Baselines:** Path-based optimizers (QAOA, MILP, Brute-Force QUBO) select from `k` shortest simple candidate paths per flow (`n = flows * k` qubits), whereas Dijkstra and Greedy route over the unconstrained full graph.
4. **Statevector Memory Boundary (`MAX_QUBITS = 20`):** Dense exact statevector simulation allocates $2^n$ state energies and is guarded at 20 qubits.
5. **Streamlit Thread-Stack Guard:** On certain platforms, Qiskit/Rust transpilation can overflow Streamlit's default script thread stack; `app.py` executes solvers inside `execute_with_expanded_stack()` with graceful size fallback (`256 MB -> 64 MB -> 16 MB -> default`).

---

## 🏆 Scientific Integrity Notice

In compliance with quantum computing benchmarking ethics:
1. **Simulation vs Hardware:** All reported quantum results represent numerical simulation (exact statevector or finite-shot sampling) executed using IBM Qiskit. Real quantum hardware execution is explicitly marked with IBM backend identifiers and job receipts.
2. **Objective Equivalence:** Comparisons between QAOA and classical baselines strictly distinguish between QUBO energy optimization and the physical network delay model.
3. **No Fabricated Advantage:** QuantumFlow demonstrates the algorithmic feasibility of QAOA for multi-commodity traffic routing and documents current NISQ scaling trade-offs without assuming unwarranted quantum supremacy.

---
*CIT – IBM Qiskit Fall Fest 2026 Submission | QuantumFlow Research Engineering Team*


## 🚀 Run on a REAL IBM Quantum Computer


### 1. Install dependencies

Use a supported Python environment (Python 3.11 or 3.12 is recommended for a smooth Qiskit setup):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Create an IBM Quantum API key

Open the [IBM Quantum Platform](https://quantum.cloud.ibm.com/), sign in, and create an API key. If your account uses a service instance, copy its CRN as well.

### 3. Set credentials in PowerShell

```powershell
$env:IBM_QUANTUM_API_KEY = "PASTE_YOUR_API_KEY"
$env:IBM_QUANTUM_INSTANCE = "PASTE_YOUR_INSTANCE_CRN"
```

The API key is read from the environment and is never printed or written to source files. `.env` is ignored by Git. Do not commit credentials.

### 4. List available real IBM QPUs

```powershell
python run_ibm.py --list-backends
```

### 5. Submit QuantumFlow to IBM Quantum

Start with a small experiment because the number of qubits is `flows × candidate paths`:

```powershell
python run_ibm.py --scenario normal --flows 2 --k 2 --reps 1 --shots 1024
```

To select a particular real backend:

```powershell
python run_ibm.py --scenario normal --flows 2 --k 2 --reps 1 --shots 1024 --backend BACKEND_NAME
```

The script first optimizes QAOA parameters on a local Statevector simulator. It then binds those parameters, transpiles the circuit for the selected IBM backend, submits it with `SamplerV2`, waits for the job result, and prints the IBM job ID, backend, counts and decoded routing plan.

**Important:** A successful submission and returned IBM job ID confirm that the circuit ran through IBM Quantum. They do not establish quantum advantage. Backend availability, account access, queue time and usage limits depend on the IBM account.
