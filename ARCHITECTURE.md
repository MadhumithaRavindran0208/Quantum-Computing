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
   - Full-featured Streamlit analytical dashboard.

2. **Source B (The GitHub Implementation — `MadhumithaRavindran0208/Quantum-Computing`):**
   - Rigid random seeding reproducibility framework.
   - Qiskit `QAOAAnsatz` integration with circuit transpilation.
   - Multi-start COBYLA optimization with randomized restarts.
   - Exact Brute-Force QUBO ground-state solver.
   - Multi-seed benchmark suite saving to CSV (`benchmark.csv`, `summary.csv`, `scaling.csv`).
   - Scaling study sweeping problem size and gate counts.

---

### 2. High-Level System Architecture

```mermaid
flowchart TD
    subgraph S1["1. Centralized Reproducibility (reproducibility.py)"]
        SeedSeq["Master SeedSequence"] --> TopoRNG["Topology RNG"]
        SeedSeq --> TrafficRNG["Traffic RNG"]
        SeedSeq --> FailRNG["Failure Injection RNG"]
        SeedSeq --> QAOARNG["QAOA Parameter RNG"]
        SeedSeq --> SampleRNG["Shot Sampling RNG"]
    end

    subgraph S2["2. Classical Network & Path Modeling"]
        Topologies["NetworkTopologies\n(8-Router Mesh, Diamond, NSFNet, Ring, Grid)"]
        Traffic["Traffic Generator\n(Flows, Demands, Surge Spikes)"]
        KPaths["k-Shortest Simple Paths\n(Loop-Free Candidate Paths P_f)"]
        Topologies --> KPaths
        Traffic --> KPaths
    end

    subgraph S3["3. Hybrid QUBO & Dedicated Ising Module (ising.py)"]
        QUBO["Unified QUBO Formulation\n• Path Latency w_i\n• Exactly-One-Path λ₁\n• Quadratic Congestion μ\n• Pairwise Overload λ₂"]
        Ising["Ising Spin Hamiltonian H_C\n(SparsePauliOp, little-endian verified)\nDual Conversion: Algebraic + Qiskit Opt"]
        KPaths --> QUBO --> Ising
    end

    subgraph S4["4. Dual QAOA Optimization Backends (qaoa_backends/)"]
        BackendA["Backend A: Custom Parameterized QAOA\n(RZ/RZZ/RX gates, COBYLA/SLSQP/Nelder-Mead)"]
        BackendB["Backend B: Qiskit QAOAAnsatz\n(Transpilation, Basis Gates, Multi-Start Restarts)"]
        Ising --> BackendA
        Ising --> BackendB
    end

    subgraph S5["5. Simulation & Telemetry Engine (simulation.py)"]
        SimEngine["Statevector Expectation + Finite-Shot Sampling\n(Preserves Shot Multiplicity & Valid-Shot Fraction)"]
        BackendA --> SimEngine
        BackendB --> SimEngine
    end

    subgraph S6["6. Classical Baselines & Common Evaluator"]
        Dijkstra["Dijkstra Shortest Path"]
        Greedy["Congestion-Aware Greedy"]
        MILP["Exact SciPy HiGHS MILP"]
        BruteForce["Exact QUBO Brute Force"]
        Evaluator["Common Evaluator\n(Physical Delay, Util Variance, Max Util, Feasibility, Cost)"]
        SimEngine --> Evaluator
        Dijkstra --> Evaluator
        Greedy --> Evaluator
        MILP --> Evaluator
        BruteForce --> Evaluator
    end
```

---

### 3. Key Architectural Innovations

#### 3.1 Centralized, Decoupled Reproducibility
- Independent random generators derive from `numpy.random.SeedSequence(master_seed).spawn(5)`.
- Guarantees that consuming random numbers during traffic generation or failure injection never shifts the initial parameter vector of the quantum optimizer or changes measurement shot distributions.

#### 3.2 Dual QAOA Circuit Backends
Users and evaluators can seamlessly choose between two distinct circuit backends via `get_qaoa_backend(name)`:
- **Backend A (`custom`):** Direct, transparent gate-level implementation (`QuantumCircuit`, `rz`, `rzz`, `rx`) supporting multiple SciPy optimizers (`COBYLA`, `SLSQP`, `Nelder-Mead`).
- **Backend B (`ansatz`):** Production `QAOAAnsatz` transpiled into target basis gates `['rz', 'rx', 'h', 'cx']` with multi-start restarts to prevent local minima entrapment.
Both backends return the identical, strongly-typed `QAOAResult` schema.

#### 3.3 Rigorous Simulation vs Hardware Boundary
- **Exact Statevector Mode:** Fast, deterministic calculation of $\langle \psi | H_C | \psi \rangle = \sum_x |\psi(x)|^2 E_{\text{QUBO}}(x)$ for development and small-scale benchmarking.
- **Finite-Shot Sampling Mode:** True measurement shot sampling that strictly preserves repeated shot outcomes when calculating the valid-sample fraction.
- **Hardware Readiness (`hardware_interface.py`):** Clean separation that accepts Qiskit Runtime credentials from environment variables (`IBMQ_API_TOKEN`) without storing secrets in git, and transpiles circuits against real IBM quantum coupling maps.
