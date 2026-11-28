# QuantumFlow: Mathematical Derivation & Formulation
## CIT – IBM Qiskit Fall Fest 2026 | Technical Monograph

---

### 1. Decision Variables

To ensure qubit counts remain tractable for near-term quantum simulation while capturing multi-commodity network contention, QuantumFlow uses a path-based binary encoding:

$$x_{f,p} \in \{0, 1\}$$

where:
- $f \in \{0, \dots, |F|-1\}$ indexes active traffic flows.
- $p \in \{0, \dots, |P_f|-1\}$ indexes candidate loop-free paths for flow $f$.
- $x_{f,p} = 1$ if flow $f$ selects candidate path $p$, and $0$ otherwise.

The total number of required qubits is:
$$N = \sum_{f=0}^{|F|-1} |P_f|$$

For instance, 4 flows with $k=3$ candidate paths each require exactly $N = 4 \times 3 = 12$ qubits.

---

### 2. Unified QUBO Objective Function

The unconstrained binary optimization objective $H(x)$ combines path propagation delay, single-path assignment feasibility, quadratic link congestion, and pairwise capacity overload penalties:

$$H(x) = \sum_{f} \sum_{p \in P_f} w_{f,p} x_{f,p} + \lambda_1 \sum_{f} \left(\sum_{p \in P_f} x_{f,p} - 1\right)^2 + \mu \sum_{e \in E} \left(\frac{U_e(x)}{C_e}\right)^2 + \lambda_2 \sum_{e \in E} \text{OverloadPenalty}_e(x)$$

#### 2.1 Term 1: Normalized Propagation Latency
$$w_{f,p} = \frac{\sum_{e \in p} l_e}{l_{\max}}$$
where $l_e$ is the physical propagation latency of edge $e$ and $l_{\max}$ is the maximum latency among all candidate paths, ensuring latency costs scale gracefully in $[0, 1]$.

#### 2.2 Term 2: Hard Exactly-One-Path Constraint ($\lambda_1$)
Every active traffic flow must be assigned exactly one route:
$$\sum_{p \in P_f} x_{f,p} = 1 \quad \forall f$$
Penalized quadratically:
$$\left(\sum_{p \in P_f} x_{f,p} - 1\right)^2 = \left(\sum_{p \in P_f} x_{f,p}\right)^2 - 2 \sum_{p \in P_f} x_{f,p} + 1$$
Because $x_{f,p} \in \{0, 1\}$, we have $x_{f,p}^2 = x_{f,p}$. Expanding:
$$\left(\sum_{p \in P_f} x_{f,p}\right)^2 = \sum_{p} x_{f,p}^2 + 2 \sum_{p < p'} x_{f,p} x_{f,p'} = \sum_{p} x_{f,p} + 2 \sum_{p < p'} x_{f,p} x_{f,p'}$$
Substituting:
$$\left(\sum_{p \in P_f} x_{f,p} - 1\right)^2 = 1 - \sum_{p \in P_f} x_{f,p} + 2 \sum_{p < p'} x_{f,p} x_{f,p'}$$
Multiplying by $\lambda_1$:
- Constant energy offset: $+\lambda_1 |F|$
- Linear diagonal contribution: $-\lambda_1 x_{f,p}$
- Off-diagonal quadratic penalty: $+2 \lambda_1 x_{f,p} x_{f,p'}$ for candidate paths of the same flow.

#### 2.3 Term 3: Exact Quadratic Link Congestion ($\mu$)
Aggregate traffic load on link $e$ is:
$$U_e(x) = \sum_{(f,p): e \in p} d_f x_{f,p}$$
where $d_f$ is flow $f$'s bandwidth demand.
Squaring the aggregate load:
$$(U_e(x))^2 = \left(\sum_{(f,p): e \in p} d_f x_{f,p}\right)^2 = \sum_{(f,p): e \in p} d_f^2 x_{f,p} + 2 \sum_{(f,p) < (f',p'): e \in p \cap p'} d_f d_{f'} x_{f,p} x_{f',p'}$$
Dividing by link capacity squared $C_e^2$ and weighting by $\mu$:
- Diagonal contribution: $\mu \sum_{e \in p} \frac{d_f^2}{C_e^2} x_{f,p}$
- Off-diagonal quadratic interaction: $2 \mu \sum_{e \in p \cap p'} \frac{d_f d_{f'}}{C_e^2} x_{f,p} x_{f',p'}$
This creates an **exact quantum repulsion**: any two flows competing for the same bottleneck link receive an energy penalty proportional to $d_f d_{f'} / C_e^2$.

#### 2.4 Term 4: Pairwise Capacity Overload Penalty ($\lambda_2$)
**Mathematical Justification & Scope:**
True capacity violation $\max(0, U_e(x) - C_e)^2$ is non-quadratic and requires continuous or binary slack variables. Adding slack variables balloons qubit requirements beyond NISQ tractability.
Instead, QuantumFlow implements a pairwise overload penalty:
1. If an individual flow exceeds capacity ($d_f > C_e$), add $\lambda_2$ to $Q_{ii}$.
2. For any pair of flows sharing link $e$, if $d_f + d_{f'} > C_e$, add $\lambda_2$ to $Q_{ij}$ ($i < j$).
*Exactness Scope:* This penalty is exact for up to 2 concurrent flows per link, and acts as an effective, well-conditioned quadratic approximation for $\ge 3$ flows. Exact network capacity feasibility is verified during post-processing decoding.

---

### 3. Mapping to Ising Cost Hamiltonian

Binary decision variables $x_i \in \{0, 1\}$ map to Pauli-$Z$ spin operators via:
$$x_i = \frac{I - Z_i}{2}, \quad x_i x_j = \frac{I - Z_i - Z_j + Z_i Z_j}{4}$$

Substituting into the upper-triangular QUBO $H(x) = \sum_i Q_{ii} x_i + \sum_{i < j} Q_{ij} x_i x_j + \text{const}$:

$$H_C = \sum_{i=0}^{N-1} h_i Z_i + \sum_{i < j} J_{ij} Z_i Z_j + E_{\text{offset}} I$$

Where:
$$h_i = -\frac{Q_{ii}}{2} - \sum_{j > i} \frac{Q_{ij}}{4} - \sum_{j < i} \frac{Q_{ji}}{4}$$
$$J_{ij} = \frac{Q_{ij}}{4}$$
$$E_{\text{offset}} = \text{const} + \sum_{i=0}^{N-1} \frac{Q_{ii}}{2} + \sum_{i < j} \frac{Q_{ij}}{4}$$

This guarantees exact mathematical equivalence:
$$\langle x | H_C | x \rangle = E_{\text{QUBO}}(x) \quad \forall x \in \{0, 1\}^N$$
verified by unit tests with numerical precision $< 10^{-8}$.
