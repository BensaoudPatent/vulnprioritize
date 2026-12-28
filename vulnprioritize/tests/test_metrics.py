import numpy as np
import pytest
from vulnprioritize.evaluation import metrics as M


def test_perfect_ranking():
    y = np.array([1, 1, 1, 0, 0, 0])
    s = np.array([1.0, 0.9, 0.8, 0.1, 0.0, 0.0])
    assert M.average_precision(y, s) == pytest.approx(1.0)
    assert M.roc_auc(y, s) == pytest.approx(1.0)
    assert M.precision_at_k(y, s, 3) == pytest.approx(1.0)
    assert M.recall_at_k(y, s, 3) == pytest.approx(1.0)
    assert M.fpr_at_k(y, s, 3) == pytest.approx(0.0)


def test_random_ranking_base_rate():
    y = np.array([0] * 90 + [1] * 10)
    s = np.random.default_rng(0).random(100)
    assert 0.05 < M.precision_at_k(y, s, 10) < 0.35