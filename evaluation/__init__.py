"""
Evaluation package.

Modules:
    dataset  - Load and validate the evaluation dataset (Q&A pairs).
    metrics  - Compute retrieval hit rate and compare chunking strategies.
"""

from .dataset import EvaluationDataset, EvalSample
from .metrics import EvaluationMetrics, StrategyResult

__all__ = ["EvaluationDataset", "EvalSample", "EvaluationMetrics", "StrategyResult"]
