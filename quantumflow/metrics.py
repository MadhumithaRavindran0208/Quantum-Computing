"""
Public Facade (Common Evaluator): Scores any routing plan identically across all solvers.
CIT – IBM Qiskit Fall Fest 2026

Delegates directly to `quantumflow.evaluator.evaluate` to guarantee identical metric scoring
across CLI benchmarks, notebooks, cloud runs, and the interactive dashboard.
"""

from quantumflow.evaluator import evaluate

__all__ = ["evaluate"]
