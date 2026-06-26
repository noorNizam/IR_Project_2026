"""Evaluation metrics for information retrieval.

Provides standard IR evaluation metrics operating on ranked result
lists:
    - ``precision_at_k``
    - ``recall_at_k``
    - ``average_precision``
    - ``map_score``
    - ``ndcg_at_k``
    - ``mean_ndcg_at_k``
    - ``evaluate_all``
"""

from .metrics import (
    average_precision,
    evaluate_all,
    map_score,
    mean_ndcg_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

__all__ = [
    "precision_at_k",
    "recall_at_k",
    "average_precision",
    "map_score",
    "ndcg_at_k",
    "mean_ndcg_at_k",
    "evaluate_all",
]
