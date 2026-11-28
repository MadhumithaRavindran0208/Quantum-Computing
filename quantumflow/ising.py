"""
Dedicated Ising Spin Hamiltonian Construction and Qiskit Verification.
CIT – IBM Qiskit Fall Fest 2026

Transforms the unified QUBO formulation into a Pauli-Z Ising cost Hamiltonian:
    H_C = sum_i h_i Z_i + sum_{i < j} J_{ij} Z_i Z_j + E_offset * I

Provides dual conversion paths:
    1. Direct algebraic conversion: x_i = (I - Z_i)/2, x_i x_j = (I - Z_i - Z_j + Z_i Z_j)/4.
    2. Qiskit Optimization's QuadraticProgram.to_ising().

Validates exact mathematical equivalence: <x|H_C|x> == E_QUBO(x) within numerical tolerance (1e-8).
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_optimization import QuadraticProgram
from quantumflow.qubo_builder import Qubo


def to_ising_algebraic(qubo: Qubo) -> Tuple[SparsePauliOp, float]:
    """
    Direct algebraic mapping of QUBO to Pauli-Z Ising Hamiltonian.
    
    Formula:
        x_i = (I - Z_i) / 2
        x_i * x_j = (I - Z_i - Z_j + Z_i * Z_j) / 4
        
    Respects Qiskit little-endian indexing:
        Qubit i corresponds to bit i. In Pauli strings, qubit i is character (n - 1 - i).
    """
    n = qubo.num_variables
    if n == 0:
        return SparsePauliOp.from_list([("I", 0.0)]), 0.0

    offset = float(qubo.const)
    h_coeffs = np.zeros(n, dtype=float)
    J_coeffs: Dict[Tuple[int, int], float] = {}

    # Process diagonal linear terms: Q[i, i] * (I - Z_i) / 2
    for i in range(n):
        c_i = float(qubo.Q[i, i])
        offset += c_i / 2.0
        h_coeffs[i] -= c_i / 2.0

    # Process off-diagonal quadratic terms: Q[i, j] * (I - Z_i - Z_j + Z_i * Z_j) / 4
    for i in range(n):
        for j in range(i + 1, n):
            q_ij = float(qubo.Q[i, j])
            if abs(q_ij) > 1e-12:
                offset += q_ij / 4.0
                h_coeffs[i] -= q_ij / 4.0
                h_coeffs[j] -= q_ij / 4.0
                J_coeffs[(i, j)] = q_ij / 4.0

    pauli_list = []

    # Single Z operators
    for i in range(n):
        if abs(h_coeffs[i]) > 1e-12:
            chars = ["I"] * n
            chars[n - 1 - i] = "Z"
            pauli_list.append(("".join(chars), float(h_coeffs[i])))

    # Two-qubit ZZ interaction operators
    for (i, j), j_val in J_coeffs.items():
        if abs(j_val) > 1e-12:
            chars = ["I"] * n
            chars[n - 1 - i] = "Z"
            chars[n - 1 - j] = "Z"
            pauli_list.append(("".join(chars), float(j_val)))

    if not pauli_list:
        pauli_list.append(("I" * n, 0.0))

    cost_operator = SparsePauliOp.from_list(pauli_list)
    return cost_operator, offset


def to_ising_qiskit_opt(qubo: Qubo) -> Tuple[SparsePauliOp, float]:
    """
    Independent validation conversion using Qiskit Optimization QuadraticProgram.to_ising().
    """
    n = qubo.num_variables
    qp = QuadraticProgram(name="QuantumFlow_QUBO")
    qp.binary_var_list(n)

    linear_dict = {i: float(qubo.Q[i, i]) for i in range(n) if abs(qubo.Q[i, i]) > 1e-12}
    quadratic_dict = {
        (i, j): float(qubo.Q[i, j])
        for i in range(n)
        for j in range(i + 1, n)
        if abs(qubo.Q[i, j]) > 1e-12
    }

    qp.minimize(constant=float(qubo.const), linear=linear_dict, quadratic=quadratic_dict)
    op, offset = qp.to_ising()
    return op, float(offset)


def to_ising(qubo: Qubo, method: str = "qiskit_opt") -> Tuple[SparsePauliOp, float]:
    """
    Main entry point for QUBO to Ising mapping.
    Default method 'qiskit_opt' uses Qiskit Optimization.
    Method 'algebraic' uses direct algebraic transformation.
    """
    if method == "algebraic":
        return to_ising_algebraic(qubo)
    return to_ising_qiskit_opt(qubo)


def verify_qubo_ising_equivalence(
    qubo: Qubo,
    cost_operator: SparsePauliOp,
    offset: float,
    tolerance: float = 1e-8,
    sample_size: Optional[int] = None
) -> bool:
    """
    Verify mathematical equivalence: for every computational basis state |x>,
        <x|H_C|x> == E_QUBO(x) within numerical tolerance.
        
    Args:
        qubo: Qubo instance.
        cost_operator: SparsePauliOp H_C.
        offset: Constant energy shift.
        tolerance: Maximum allowed float discrepancy (default 1e-8).
        sample_size: If specified, test random sample of bitstrings instead of all 2^n.
    """
    n = qubo.num_variables
    total_states = 2 ** n

    if sample_size is not None and sample_size < total_states:
        # Sample random bitstrings
        rng = np.random.default_rng(42)
        test_indices = rng.choice(total_states, size=sample_size, replace=False)
    else:
        test_indices = range(total_states)

    # For small n <= 14, compare directly with matrix diagonal
    if n <= 14 and sample_size is None:
        ising_diag = np.real(np.diag(cost_operator.to_matrix())) + offset
        qubo_energies = qubo.compute_all_energies()
        return bool(np.allclose(ising_diag, qubo_energies, atol=tolerance))

    # General evaluation using Statevector
    for idx in test_indices:
        # Bitstring where bit i is qubit i
        # Qiskit label: rightmost char is qubit 0, leftmost char is qubit n-1
        label = format(idx, f"0{n}b")
        sv = Statevector.from_label(label)
        ising_exp = float(sv.expectation_value(cost_operator).real) + offset

        # Variable value x_i is bit i of idx
        # In label (length n), character (n - 1 - i) is qubit i
        qubo_val = qubo.evaluate_bitstring(idx)

        if abs(ising_exp - qubo_val) > tolerance:
            raise ValueError(
                f"Ising and QUBO energy mismatch for state |{label}>: "
                f"Ising={ising_exp:.10f}, QUBO={qubo_val:.10f}, diff={abs(ising_exp - qubo_val)}"
            )

    return True
