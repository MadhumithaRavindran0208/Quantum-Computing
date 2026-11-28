"""
Public Facade (Stage 2): QUBO Construction, Energy Evaluation, and Bitstring Decoding.
CIT – IBM Qiskit Fall Fest 2026

Delegates directly to the unified `qubo_builder` implementation engine so all scripts,
notebooks, and QAOA backends share a single canonical `Qubo` schema and penalty model.
"""

from quantumflow.qubo_builder import (
    DEFAULT_LAM1 as LAM1,
    DEFAULT_LAM2 as LAM2,
    DEFAULT_MU as MU,
    MAX_QUBITS,
    Qubo,
    path_lat,
    build_qubo,
    energies,
    decode,
)

__all__ = [
    "LAM1",
    "LAM2",
    "MU",
    "MAX_QUBITS",
    "Qubo",
    "path_lat",
    "build_qubo",
    "energies",
    "decode",
]
