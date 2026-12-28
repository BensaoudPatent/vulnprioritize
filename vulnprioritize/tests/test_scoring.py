import numpy as np
import pytest
from vulnprioritize.scoring.context import (
    category_prior, dependency_impact, final_score,
)
from vulnprioritize.features.category import CATEGORIES


def test_category_prior_bounds():
    p = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])  # Database
    assert category_prior(p) == pytest.approx(1.0)
    p = np.array([0, 0, 0, 0, 0, 0, 0, 1.0])  # Other
    assert category_prior(p) == pytest.approx(0.0)


def test_dependency_impact_eta():
    assert dependency_impact(0.5, 0.9, eta=1.0) == pytest.approx(0.5)
    assert dependency_impact(0.5, 0.9, eta=0.0) == pytest.approx(0.9)
    assert dependency_impact(0.5, 0.9, eta=0.5) == pytest.approx(0.7)


def test_final_score_weights_sum_to_one():
    lam = {"cvss": 0.35, "dep": 0.25, "epss": 0.40, "prop": 0.0}
    assert sum(lam.values()) == pytest.approx(1.0)
    assert final_score(0.5, 0.5, 0.5, 0.0, lam) == pytest.approx(0.5)