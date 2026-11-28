# QuantumFlow: Architecture & Source Integration Blueprint
## CIT – IBM Qiskit Fall Fest 2026 | Unified Research Platform

---

### 1. Executive Integration Overview

The unified **QuantumFlow** platform merges two distinct codebases into a single research-grade, reproducible, hybrid quantum-classical network optimization engine:

1. **Source A (The ZIP Implementation):**
   - Rich multi-topology modeling (NSFNet, Bottleneck Diamond, Ring-Mesh, Grid).
   - Dynamic failure injection (`inject_link_failure`, `restore_link`).
   - Custom parameterized QAOA circuit with explicit $RZ$, $RZZ$, $RX$ gates.
   - Comprehensive multi-metric evaluation & interactive Plotly visualization.
   - Full-featured Streamlit analytical dashboard (`app.py`).

2. **Source B (The GitHub Implementation — `MadhumithaRavindran0208/Quantum-Computing`):**
   - Rigid random seeding reproducibility framework (`reproducibility.py`).
   - Qiskit `QAOAAnsatz` integration with circuit transpilation.
   - Multi-start COBYLA optimization with randomized restarts.
   - Exact Brute-Force QUBO ground-state solver.
   - Multi-seed benchmark suite saving to CSV (`benchmark.csv`, `summary.csv`, `scaling.csv`).
   - Real IBM Quantum hardware (`run_ibm.py`) and qBraid cloud (`run_qbraid.py`) runners.
   - Interactive Jupyter evaluation notebook (`QuantumFlow_Demo.ipynb`).

3. **Advanced Telemetry & NISQ Robustness (Inspired by `hybrid-qaoa-spacecraft`):**
   - Telemetry-grounded link weighting and jitter modeling for dynamic network states.
   - Configurable NISQ depolarizing noise channel emulation in simulation.
   - Approximation ratio $\alpha = \frac{E_{\text{worst}} - \langle H \rangle}{E_{\text{worst}} - E_{\min}}$ tracking to study noise-induced objective degradation under physical quantum constraints.

---

### 2. Two-Tier Modular Organization (Facades vs Implementation Engines)

To prevent evaluator confusion regarding side-by-side module names, QuantumFlow implements a clean **Two-Tier Architecture**:

```
QuantumFlow Platform
├── TIER 1: Public Facades & Quick Entrypoints (Lightweight, Functional API)
│   ├── network.py            <-- High-level topology, flow, candidate path, & scenario builder
│   ├── qubo.py               <-- Concise QUBO matrix compiler, energies, & decoder
│   ├── qaoa.py               <-- High-level QAOA runner, NISQ noise emulator, IBM & qBraid runners
│   ├── metrics.py            <-- Functional routing plan evaluator
│   ├── run_benchmark.py      <-- CLI benchmark suite tool (arguments, multi-seed CSV generator)
│   ├── run_ibm.py            <-- CLI runner for IBM Quantum Runtime hardware (SamplerV2)
│   ├── run_qbraid.py         <-- CLI runner for qBraid cloud QPUs & simulators
│   └── QuantumFlow_Demo.ipynb<-- Interactive step-by-step evaluation notebook
│
└── TIER 2: Deep Core Implementation Engines (Extensible, Object-Oriented Framework)
    ├── network_model.py      <-- Full NetworkTopology class, multi-topology presets, telemetry links
    ├── qubo_builder.py       <-- Extended QUBOBuilder class, sensitivity tuning, pairwise overload
    ├── ising.py              <-- Dual algebraic & Qiskit Optimization Ising Hamiltonian verifier
    ├── qaoa_backends/        <-- Modular pluggable QAOA backends (Custom parameterized vs Qiskit ansatz)
    ├── qaoa_solver.py        <-- Backwards-compatible class wrapper preserving Source A API
    ├── simulation.py         <-- Statevector engine, shot-multiplicity preserving sampler, NISQ noise
    ├── baselines.py          <-- Classical solvers: Dijkstra, Greedy, SciPy HiGHS MILP, Brute-Force
    ├── evaluator.py          <-- Comprehensive RoutingEvaluator class and multi-metric suite
    ├── benchmark.py          <-- Core internal benchmarking harness function (run_instance)
    ├── hardware_interface.py <-- Zero-token-leakage IBM Quantum execution manager
    ├── reproducibility.py    <-- Centralized SeedSequence decoupled multi-subsystem RNG manager
    └── visualizer.py         <-- Plotly figures for network topologies, convergence, radar charts
```

#### Detailed Facade vs Engine Mapping

| Facade / Entrypoint (Tier 1) | Engine Module (Tier 2) | Role & Architectural Purpose |
| :--- | :--- | :--- |
| `network.py` (2.5 KB) | `network_model.py` (11.5 KB) | `network.py` provides the functional API (`make_topology`, `make_flows`, `candidate_paths`, `build_scenario`) consumed by notebooks and hardware runners. `network_model.py` contains the complete `NetworkTopology` class, supporting 5 network presets (NSFNet, Diamond, Ring, Grid, Mesh), dynamic edge severing/restoration, and telemetry link qualities. |
| `qubo.py` (2.8 KB) | `qubo_builder.py` (11.7 KB) | `qubo.py` provides the concise matrix formulation ($Q$, const, energies, decode) for quick scripting. `qubo_builder.py` provides the comprehensive `QUBOBuilder` class with parameter sensitivity sweeps ($\lambda_1, \lambda_2, \mu$) and path-edge incidence indexing. |
| `qaoa.py` (6.9 KB) | `qaoa_solver.py` & `qaoa_backends/` | `qaoa.py` provides direct functional execution (`run_qaoa`, `run_qaoa_ibm`, `run_qaoa_qbraid`, noise emulation). `qaoa_backends/` implements the pluggable backend hierarchy (`BaseQAOABackend`, `CustomQAOABackend` with explicit gate decomposition, `QiskitAnsatzBackend` with transpiled `QAOAAnsatz`). |
| `metrics.py` (1.2 KB) | `evaluator.py` (5.7 KB) | `metrics.py` scores routing plans using the standard physical delay function $l_e \cdot (1 + U_e/C_e)$. `evaluator.py` wraps this into an object-oriented `RoutingEvaluator` with structured `SolutionMetrics`. |
| `run_benchmark.py` (5.2 KB) | `quantumflow/benchmark.py` (4.1 KB) | `run_benchmark.py` is the top-level CLI executable parsing command-line flags (`--scenario`, `--seeds`, `--flows`, `--k`, `--reps`) and writing CSV outputs to `results/`. `quantumflow/benchmark.py` is the internal testing harness containing the core `run_instance()` evaluation function across all 5 solvers. |

---

### 3. High-Level System Architecture Diagram

```mermaid
flowchart TD
    subgraph S1["1. Centralized Reproducibility (reproducibility.py)"]
        SeedSeq["Master SeedSequence"] --> TopoRNG["Topology RNG"]
        SeedSeq --> TrafficRNG["Traffic RNG"]
        SeedSeq --> FailRNG["Failure Injection RNG"]
        SeedSeq --> QAOARNG["QAOA Parameter RNG"]
        SeedSeq --> SampleRNG["Shot Sampling RNG"]
    end

    subgraph S2["2. Classical Network & Path Modeling (network_model.py & network.py)"]
        Topologies["NetworkTopologies\n(8-Router Mesh, Diamond, NSFNet, Ring, Grid)\nTelemetry Link Weights & Jitter"]
        Traffic["Traffic Generator\n(Flows, Demands, Surge Spikes)"]
        KPaths["k-Shortest Simple Paths\n(Loop-Free Candidate Paths P_f)"]
        Topologies --> KPaths
        Traffic --> KPaths
    end

    subgraph S3["3. Hybrid QUBO & Dedicated Ising Module (qubo_builder.py & ising.py)"]
        QUBO["Unified QUBO Formulation\n• Path Latency w_i\n• Exactly-One-Path λ₁\n• Quadratic Congestion μ\n• Pairwise Overload λ₂"]
        Ising["Ising Spin Hamiltonian H_C\n(SparsePauliOp, little-endian verified)\nDual Conversion: Algebraic + Qiskit Opt"]
        KPaths --> QUBO --> Ising
    end

    subgraph S4["4. Pluggable QAOA Optimization (qaoa_backends/ & qaoa.py)"]
        BackendA["Backend A: Custom Parameterized QAOA\n(RZ/RZZ/RX gates, COBYLA/SLSQP/Nelder-Mead)"]
        BackendB["Backend B: Qiskit QAOAAnsatz\n(Transpilation, Basis Gates, Multi-Start Restarts)"]
        BackendC["Backend C: Cloud Hardware & Simulators\n(IBM Quantum SamplerV2 & qBraid Cloud QPUs)"]
        Ising --> BackendA
        Ising --> BackendB
        Ising --> BackendC
    end

    subgraph S5["5. Simulation & NISQ Noise Modeling (simulation.py)"]
        SimEngine["Statevector Expectation + Finite-Shot Sampling\n(Preserves Shot Multiplicity, Depolarizing Noise, Approx Ratio)"]
        BackendA --> SimEngine
        BackendB --> SimEngine
    end

    subgraph S6["6. Classical Baselines & Common Evaluator (baselines.py & evaluator.py)"]
        Dijkstra["Dijkstra Shortest Path"]
        Greedy["Congestion-Aware Greedy"]
        MILP["Exact SciPy HiGHS MILP"]
        BruteForce["Exact QUBO Brute Force"]
        Evaluator["Common Evaluator\n(Physical Delay, Util Variance, Max Util, Feasibility, Cost)"]
        SimEngine --> Evaluator
        BackendC --> Evaluator
        Dijkstra --> Evaluator
        Greedy --> Evaluator
        MILP --> Evaluator
        BruteForce --> Evaluator
    end
```

---

### 4. Key Architectural Innovations

#### 4.1 Centralized, Decoupled Reproducibility
- Independent random generators derive from `numpy.random.SeedSequence(master_seed).spawn(5)`.
- Guarantees that consuming random numbers during traffic generation or failure injection never shifts the initial parameter vector of the quantum optimizer or changes measurement shot distributions.

#### 4.2 Dual QAOA Circuit Backends
Users and evaluators can seamlessly choose between two distinct circuit backends via `get_qaoa_backend(name)`:
- **Backend A (`custom`):** Direct, transparent gate-level implementation (`QuantumCircuit`, `rz`, `rzz`, `rx`) supporting multiple SciPy optimizers (`COBYLA`, `SLSQP`, `Nelder-Mead`).
- **Backend B (`ansatz`):** Production `QAOAAnsatz` transpiled into target basis gates `['rz', 'rx', 'h', 'cx']` with multi-start restarts to prevent local minima entrapment.
Both backends return the identical, strongly-typed `QAOAResult` schema.

#### 4.3 Realistic NISQ Noise Emulation & Approximation Ratio
Inspired by space and satellite quantum optimization research:
- Emulates physical depolarizing noise channels: $p_{\text{noisy}}(x) = (1 - \lambda) p(x) + \frac{\lambda}{2^n}$.
- Computes approximation ratio $\alpha = \frac{E_{\text{worst}} - \langle H \rangle}{E_{\text{worst}} - E_{\min}}$ across problem sizes and varying noise rates.

#### 4.4 Cloud Hardware Execution Ready
- Direct support for real IBM Quantum hardware (`run_ibm.py`) using `qiskit-ibm-runtime` and `SamplerV2`.
- Direct support for qBraid cloud QPUs and simulators (`run_qbraid.py`).
- Interactive dashboard UI incorporates an IBM Quantum submission expander displaying Job ID, ISA Depth, Valid-sample fraction, and Ground-state probability.
