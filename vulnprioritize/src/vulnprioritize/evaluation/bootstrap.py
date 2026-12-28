"""Paired bootstrap, paired permutation, BH correction, DeLong test."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def paired_bootstrap(y_true, scores_a, scores_b, metric, n_boot=10000,
                     seed=42, alpha=0.05):
    """Point estimate and 95% percentile CI of metric(a) − metric(b)."""
    y = np.asarray(y_true)
    a = np.asarray(scores_a)
    b = np.asarray(scores_b)
    rng = np.random.default_rng(seed)
    point = metric(y, a) - metric(y, b)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = metric(y[idx], a[idx]) - metric(y[idx], b[idx])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def paired_permutation(y_true, scores_a, scores_b, metric, n_perm=10000,
                       seed=42) -> float:
    """Two-sided paired permutation p-value."""
    y = np.asarray(y_true)
    a = np.asarray(scores_a)
    b = np.asarray(scores_b)
    obs = metric(y, a) - metric(y, b)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        swap = rng.random(len(y)) < 0.5
        a_, b_ = np.where(swap, b, a), np.where(swap, a, b)
        d = metric(y, a_) - metric(y, b_)
        if abs(d) >= abs(obs):
            count += 1
    return (count + 1) / (n_perm + 1)


def bh_correct(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n)
    running = 1.0
    for i in range(n - 1, -1, -1):
        running = min(running, ranked[i] * n / (i + 1))
        adj[i] = running
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out.tolist()


def delong(y_true, scores_a, scores_b) -> float:
    """DeLong two-sided p-value for correlated ROC-AUC."""
    # DeLong 1988; see Sun & Xu 2014 for the fast implementation.
    from scipy.stats import norm
    y = np.asarray(y_true)
    pos = y == 1
    neg = ~pos
    m, n = pos.sum(), neg.sum()
    if m == 0 or n == 0:
        return 1.0

    def _placements(s):
        return (s[pos][:, None] > s[neg][None, :]).mean(axis=1), \
               (s[pos][:, None] > s[neg][None, :]).mean(axis=0), \
               (s[pos][:, None] > s[neg][None, :]).mean()

    v10_a, v01_a, theta_a = _placements(np.asarray(scores_a))
    v10_b, v01_b, theta_b = _placements(np.asarray(scores_b))
    s10 = np.cov(np.stack([v10_a, v10_b]))
    s01 = np.cov(np.stack([v01_a, v01_b]))
    S = s10 / m + s01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return 1.0
    z = (theta_a - theta_b) / np.sqrt(var)
    return float(2 * (1 - norm.cdf(abs(z))))