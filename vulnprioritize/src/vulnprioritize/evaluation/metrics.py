"""Top-k and threshold-free metrics for E1."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score, roc_auc_score as _sk_roc_auc,
)


def average_precision(y_true, scores) -> float:
    return float(average_precision_score(y_true, scores))


def roc_auc(y_true, scores) -> float:
    return float(_sk_roc_auc(y_true, scores))


def _top_k(y_true: np.ndarray, scores: np.ndarray, k: int):
    """Indices of top-k by score with deterministic tie-break (CVE order)."""
    order = np.argsort(-scores, kind="stable")
    return order[:k]


def precision_at_k(y_true, scores, k: int) -> float:
    if k <= 0:
        return 0.0
    idx = _top_k(np.asarray(y_true), np.asarray(scores), k)
    return float(np.sum(np.asarray(y_true)[idx]) / k)


def recall_at_k(y_true, scores, k: int) -> float:
    y = np.asarray(y_true)
    if y.sum() == 0:
        return 0.0
    idx = _top_k(y, np.asarray(scores), k)
    return float(y[idx].sum() / y.sum())


def fpr_at_k(y_true, scores, k: int) -> float:
    y = np.asarray(y_true)
    if (len(y) - y.sum()) == 0:
        return 0.0
    idx = _top_k(y, np.asarray(scores), k)
    return float((1 - y[idx]).sum() / (len(y) - y.sum()))


def ndcg_at_k(y_true, scores, k: int) -> float:
    y = np.asarray(y_true, dtype=float)
    idx = _top_k(y, np.asarray(scores), k)
    gains = y[idx] / np.log2(np.arange(2, len(idx) + 2))
    ideal = np.sort(y)[::-1][:k] / np.log2(np.arange(2, k + 2))
    denom = ideal.sum()
    return float(gains.sum() / denom) if denom > 0 else 0.0