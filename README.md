# ⚛️ QUANTUMFLOW: Unified Hybrid Quantum-Classical Network Optimization Engine
## CIT – IBM Qiskit Fall Fest 2026 | Research Platform Integration

[![Python 3.10–3.14](https://img.shields.io/badge/python-3.10--3.14-blue.svg)](https://www.python.org/)
[![IBM Qiskit](https://img.shields.io/badge/qiskit-2.x-6929C4.svg)](https://qiskit.org/)
[![Tests Passing](https://img.shields.io/badge/pytest-32%20passed-10B981.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 Executive Summary

Modern communication networks operate under dynamic traffic fluctuations, localized bottleneck congestion, and unexpected hardware or optical link disruptions. Traditional shortest-path routing mechanisms (such as Dijkstra's algorithm) calculate routes for individual flows in isolation, ignoring coupled link-capacity constraints across concurrent demands.

**QuantumFlow** is a unified, reproducible, hybrid quantum-classical optimization platform designed to solve coupled multi-flow network routing challenges using the **Quantum Approximate Optimisation Algorithm (QAOA)** and **IBM Qiskit**.

This platform unifies the advanced topological modeling and interactive dashboard from the **ZIP implementation** with the rigorous reproducibility, Qiskit `QAOAAnsatz`, multi-start COBYLA, and multi-seed benchmarking framework from the **GitHub repository** (`MadhumithaRavindran0208/Quantum-Computing`).

---

## 🔬 Source Integration Matrix

| Engineering Dimension | Source A (ZIP Archive) | Source B (GitHub Repository) | QuantumFlow Unified Platform |
| :--- | :--- | :--- | :--- |
| **Network Topologies** | NSFNet, Diamond, Ring, Grid | Fixed 8-Router Mesh with Chords | **All 5 Topologies Supported** |
| **Failure Simulation** | Manual link severing & restore | Automated busiest-link severance | **Both Manual & Automated Shortest-Path Bottleneck Severance** |
| **Reproducibility** | Configurable seed | Seeded `Random` & `default_rng` | **Centralized `SeedSequence` Decoupled Multi-RNG System** |
| **QUBO Formulation** | Modular `QUBOBuilder` class | Compact upper-triangular matrix | **Reconciled Slack-Free QUBO with Pairwise Overload & Congestion** |
| **Ising Conversion** | Custom Pauli mapping | `QuadraticProgram.to_ising()` | **Dual Mapping with Automatic `<x\|H_C\|x> == E(x)` Verification** |
| **QAOA Backends** | Custom `QuantumCircuit` | Qiskit `QAOAAnsatz` | **Selectable Dual Backends (`custom` & `ansatz`)** |
| **Optimization** | Single-start COBYLA/SLSQP | Multi-start restarts (3x) | **Multi-Start Restarts + COBYLA / SLSQP / Nelder-Mead** |
| **Simulation** | Exact Statevector | Statevector diagonal product | **Exact Statevector + Finite-Shot Sampling Engine** |
| **Baselines** | Dijkstra, Heuristic, MILP | Dijkstra, Greedy, MILP, Brute-Force | **Dijkstra, Greedy, HiGHS MILP, Exact QUBO Brute-Force** |
| **User Interface** | Detailed Streamlit/Plotly dashboard | Minimal Streamlit dashboard | **Unified Analytical Dashboard with Topology, Internals & Saved Data** |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Reproducibility["1. Centralized Reproducibility Engine"]
        SeedSeq["Master SeedSequence"] --> RNG1["Topology RNG"]
        SeedSeq --> RNG2["Traffic Demand RNG"]
        SeedSeq --> RNG3["Failure Injection RNG"]
        SeedSeq --> RNG4["QAOA Parameter RNG"]
        SeedSeq --> RNG5["Shot Sampling RNG"]
    end

    subgraph Modeling["2. Classical Network & Path Generation"]
        Topos["Topologies (8-Router Mesh, Diamond, NSFNet, Ring, Grid)"]
        FlowGen["Multi-Commodity Traffic Demands"]
        KPaths["k-Shortest Loop-Free Candidate Paths P_f"]
        Topos --> KPaths
        FlowGen --> KPaths
    end

    subgraph Formulation["3. Slack-Free QUBO & Dedicated Ising Module"]
        QUBOModel["QUBO Energy E(x)\n• Latency w_i\n• One-Hot λ₁\n• Quadratic Congestion μ\n• Pairwise Overload λ₂"]
        IsingModel["Ising Cost Hamiltonian H_C\n(SparsePauliOp, validated to 1e-8 tolerance)"]
        KPaths --> QUBOModel --> IsingModel
    end

    subgraph Quantum["4. Dual QAOA Optimization Backends"]
        AnsatzA["Backend A: Custom Parameterized QAOA\n(RZ / RZZ / RX Gates, COBYLA / SLSQP)"]
        AnsatzB["Backend B: Qiskit QAOAAnsatz\n(Transpiled Basis Gates, Multi-Start Restarts)"]
        IsingModel --> AnsatzA
        IsingModel --> AnsatzB
    end

    subgraph Execution["5. Simulation & Telemetry"]
        Sim["Statevector Expectation + Finite-Shot Sampling\n(Preserves Repeated Shot Outcomes)"]
        AnsatzA --> Sim
        AnsatzB --> Sim
    end

    subgraph Benchmarking["6. Classical Baselines & Common Evaluator"]
        Dijkstra["Dijkstra Shortest Path"]
        Greedy["Congestion-Aware Greedy"]
        MILP["Exact SciPy HiGHS MILP"]
        BruteForce["Exact QUBO Brute Force"]
        CommonEval["Common Network Evaluator\n(Physical Delay, Overload Count, Variance, Cost)"]
        Sim --> CommonEval
        Dijkstra --> CommonEval
        Greedy --> CommonEval
        MILP --> CommonEval
        BruteForce --> CommonEval
    end
```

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

---

## 📊 Empirical Benchmark Results

### 1. Scenario Benchmark (8-Router Mesh, 3 Flows, 2 Seeds Averaged)
```
========================================================================================================
scenario      solver                   avg_latency  worst_latency  max_util  util_variance  total_cost  time_s
--------------------------------------------------------------------------------------------------------
normal        Dijkstra                       3.738          4.900     0.438          0.008       1.211   0.000
              Greedy                         3.738          4.900     0.438          0.008       1.211   0.000
              MILP                           3.738          4.900     0.438          0.008       1.211   0.004
              Exact (QUBO brute force)       3.738          4.900     0.438          0.008       1.211   0.000
              QAOA                           3.738          4.900     0.438          0.008       1.211   0.271
--------------------------------------------------------------------------------------------------------
failure       Dijkstra                       7.300         12.688     0.750          0.043       2.229   0.000
              Greedy                         7.300         12.688     0.750          0.043       2.229   0.000
              MILP                           7.046         12.675     0.562          0.015       2.208   0.003
              Exact (QUBO brute force)       7.046         12.675     0.562          0.015       2.208   0.000
              QAOA                           7.046         12.675     0.562          0.015       2.208   0.133
--------------------------------------------------------------------------------------------------------
multi_failure Dijkstra                      11.379         15.358     0.975          0.075       3.802   0.000
              Greedy                        10.585         14.225     0.975          0.068       3.534   0.000
              MILP                          10.585         14.225     0.975          0.068       3.534   0.003
              Exact (QUBO brute force)      10.585         14.225     0.975          0.068       3.534   0.000
              QAOA                          10.585         14.225     0.975          0.068       3.534   0.155
========================================================================================================
```
*Key Finding:* Under physical link disruptions (`failure` and `multi_failure`), Dijkstra suffered high latency (11.38 ms) and congestion. Both MILP, Exact Brute Force, and QAOA successfully rerouted traffic, reducing average delay to 10.58 ms and lowering total cost by 7.1%.

### 2. Qubit and Flow Scaling Telemetry (`results/scaling.csv`)
```
========================================================================================================
Flows  Qubits  Circuit Depth  2-Qubit Gates  Energy Evaluations  Time (s)  Valid Shot %  P(Ground)  Gap
--------------------------------------------------------------------------------------------------------
3         9.0           71.0           84.0               216.5     2.13s        55.13%     0.0568 0.24
4        12.0           87.5          134.0               221.0     4.63s        48.56%     0.0192 0.53
5        15.0          107.0          212.0               240.0    39.63s        36.23%     0.0102 0.27
========================================================================================================
```

---

## 🚀 Installation & Quickstart

### 1. Prerequisites
- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- Git

### 2. Setup
```bash
git clone https://github.com/your-org/QuantumFlow.git
cd QuantumFlow
pip install -r requirements.txt
```

### 3. Run Comprehensive Test Suite (32 Tests, 100% Pass)
```bash
# Windows
$env:PYTHONPATH="."
pytest tests/ -v

# Linux / macOS
export PYTHONPATH="."
pytest tests/ -v
```

### 4. Execute Automated CLI Benchmarks
```bash
# Run multi-seed benchmark across all 4 scenarios
python run_benchmark.py --seeds 3 --flows 4 --k 3 --reps 2

# Run with scaling sweep enabled
python run_benchmark.py --seeds 2 --flows 3 --scaling
```

### 5. Launch Interactive Analytical Dashboard
```bash
# Windows (via batch launcher or terminal)
launch_dashboard.bat
# or
streamlit run app.py

# Linux / macOS (via shell launcher or terminal)
chmod +x launch_dashboard.sh run_benchmark.sh
./launch_dashboard.sh
```

---

## 📂 Repository File Structure

```
QuantumFlow/
├── quantumflow/
│   ├── __init__.py                 # Unified package exports
│   ├── reproducibility.py          # Centralized SeedSequence & independent RNG management
│   ├── network_model.py            # Unified topologies: 8-router mesh, Diamond, NSFNet, Ring, Grid
│   ├── traffic_generator.py        # Reproducible flows, surge, demand spikes, presets
│   ├── candidate_paths.py          # k-shortest loop-free paths, Yen's algorithm, validation
│   ├── qubo_builder.py             # Unified QUBO builder, pairwise overload, linear latency, one-hot
│   ├── ising.py                    # Dedicated QUBO-to-Ising mapping (algebraic + Qiskit Opt)
│   ├── qaoa_backends/
│   │   ├── __init__.py             # Backend factory and exports
│   │   ├── common.py               # Unified QAOAResult, base classes, telemetry, metrics
│   │   ├── custom_qaoa.py          # Backend A: Parameterized QuantumCircuit (COBYLA/SLSQP)
│   │   └── qiskit_ansatz.py        # Backend B: Qiskit QAOAAnsatz with restarts & transpile
│   ├── simulation.py               # Statevector expectation & finite-shot sampling engine
│   ├── baselines.py                # Dijkstra, Congestion-aware Greedy, SciPy HiGHS MILP, Brute-force
│   ├── evaluator.py                # Unified metrics (delay model, max/mean util, variance, cost)
│   ├── visualizer.py               # Interactive Plotly network visualizers, radar, convergence
│   └── hardware_interface.py       # Modular IBM Quantum Runtime readiness interface
├── tests/                          # 32 Comprehensive Unit & Integration Tests (100% Pass)
│   ├── test_reproducibility.py     # Independent RNG, SeedSequence determinism
│   ├── test_network.py             # Topologies, failures, connectivity
│   ├── test_traffic_generator.py   # Flow generation, surge, seeding
│   ├── test_candidate_paths.py     # k-shortest simple paths, pruning
│   ├── test_qubo.py                # Matrix symmetry, one-hot constraint, direct energy
│   ├── test_ising.py               # Mathematical equivalence <x|H_C|x> == E_QUBO(x)
│   ├── test_qaoa_backends.py       # Custom vs QAOAAnsatz comparison, parameter binding
│   ├── test_simulation.py          # Exact statevector vs finite-shot statistics
│   ├── test_baselines.py           # Dijkstra, Greedy, HiGHS MILP, Brute force
│   └── test_integration.py         # Full multi-seed benchmark flow & scaling sweep
├── results/                        # Pre-generated and live benchmark data
│   ├── benchmark.csv               # Raw multi-seed run rows
│   ├── summary.csv                 # Aggregated metrics by scenario & solver
│   └── scaling.csv                 # Problem scaling study data
├── data/
│   └── scenarios.json              # Pre-defined test scenarios
├── app.py                          # Unified Streamlit Analytical Dashboard
├── run_benchmark.py                # Unified CLI benchmark runner
├── scaling_sweep.py                # Dedicated scaling sweep CLI
├── launch_dashboard.bat            # Windows dashboard launcher
├── run_benchmark.bat               # Windows benchmark launcher
├── launch_dashboard.sh             # Linux/macOS dashboard launcher
├── run_benchmark.sh                # Linux/macOS benchmark launcher
├── requirements.txt                # Version-pinned, cross-platform requirements
├── .gitignore                      # Clean repository ignore file
├── README.md                       # Complete documentation & project submission report
├── ARCHITECTURE.md                 # System architecture & integration documentation
└── MATHEMATICAL_DERIVATION.md      # Mathematical derivation of QUBO & Ising mapping
```

---

## 🏆 Scientific Integrity & Verification Notice

In compliance with quantum computing benchmarking ethics:
1. **Simulation vs Hardware:** All reported quantum results represent numerical simulation (exact statevector or finite-shot sampling) executed using IBM Qiskit. No results are claimed as physical quantum hardware execution without hardware job receipts.
2. **Objective Equivalence:** Comparisons between QAOA and classical baselines strictly distinguish between QUBO energy optimization and the physical network delay model.
3. **No Fabricated Advantage:** QuantumFlow demonstrates the algorithmic feasibility of QAOA for multi-commodity traffic routing and documents current NISQ scaling trade-offs without assuming unwarranted quantum supremacy.

---
*CIT – IBM Qiskit Fall Fest 2026 Submission | QuantumFlow Research Engineering Team*
