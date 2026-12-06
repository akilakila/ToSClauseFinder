"""Ranking metrics. `ranked_rel` is a 0/1 list in ranked order; `n_rel` is the total relevant count."""
import numpy as np


def precision_at_k(ranked_rel, k):
    return float(np.sum(ranked_rel[:k])) / k


def recall_at_k(ranked_rel, k, n_rel):
    return float(np.sum(ranked_rel[:k])) / n_rel if n_rel else 0.0


def average_precision(ranked_rel, n_rel):
    if not n_rel:
        return 0.0
    hits, total = 0, 0.0
    for i, r in enumerate(ranked_rel, start=1):
        if r:
            hits += 1
            total += hits / i
    return total / n_rel


def rank(scores: np.ndarray) -> np.ndarray:
    """Descending by score; ties keep document order (what a reader scanning top-down would see)."""
    return np.lexsort((np.arange(len(scores)), -scores))
