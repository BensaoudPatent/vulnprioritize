"""Baseline scores for E1 (Section III-B)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from ..features.cvss import normalize_cvss, vector_components


def score_cvss(df: pd.DataFrame) -> np.ndarray:
    return df["cvss_v3_base"].apply(normalize_cvss).to_numpy()


def score_epss(df: pd.DataFrame) -> np.ndarray:
    return df["epss"].to_numpy(dtype=float)


def score_threshold(df: pd.DataFrame) -> np.ndarray:
    """Tier by EPSS ≥ 0.1, ties broken by CVSS."""
    return (
        (df["epss"].to_numpy() >= 0.1).astype(float) * 100.0
        + df["cvss_v3_base"].to_numpy()
    )


def score_cvss_epss(df: pd.DataFrame, weight_on_cvss: float = 0.45) -> np.ndarray:
    s = score_cvss(df)
    e = score_epss(df)
    return weight_on_cvss * s + (1 - weight_on_cvss) * e


def _tabular_features(df: pd.DataFrame,
                      categories: list[str]) -> np.ndarray:
    """CVSS components + EPSS + EPSS percentile + category one-hots."""
    comps = df["cvss_v3_vector"].apply(vector_components)
    av = comps.apply(lambda c: {"N": 4, "A": 3, "L": 2, "P": 1}.get(c.get("AV"), 0))
    ac = comps.apply(lambda c: {"L": 2, "H": 1}.get(c.get("AC"), 0))
    pr = comps.apply(lambda c: {"N": 0, "L": 1, "H": 2}.get(c.get("PR"), 0))
    ui = comps.apply(lambda c: {"N": 1, "R": 0}.get(c.get("UI"), 0))
    sc = comps.apply(lambda c: {"U": 0, "C": 1}.get(c.get("S"), 0))
    cia = comps.apply(lambda c: sum(
        {"N": 0, "L": 1, "H": 2}.get(c.get(x), 0) for x in ("C", "I", "A")))
    base = pd.DataFrame({
        "cvss": df["cvss_v3_base"].to_numpy(),
        "epss": df["epss"].to_numpy(),
        "pct": df["percentile"].to_numpy(),
        "av": av, "ac": ac, "pr": pr, "ui": ui, "s": sc, "cia": cia,
    })
    cat = pd.get_dummies(df["category"], prefix="cat")
    cat = cat.reindex(columns=[f"cat_{c}" for c in categories], fill_value=0)
    return pd.concat([base, cat], axis=1).to_numpy(dtype=float)


def score_logreg(df, y, categories, C: float = 1.0):
    X = _tabular_features(df, categories)
    clf = Pipeline([("scaler", StandardScaler()),
                    ("lr", LogisticRegression(C=C, max_iter=2000))])
    clf.fit(X, y)
    return clf.predict_proba(X)[:, 1]


def score_gbt(df, y, categories, n_estimators: int = 200,
              max_depth: int = 6, learning_rate: float = 0.05):
    X = _tabular_features(df, categories)
    clf = GradientBoostingClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, random_state=42,
    )
    clf.fit(X, y)
    return clf.predict_proba(X)[:, 1]


def score_ssvc(df: pd.DataFrame) -> np.ndarray:
    """
    SSVC subset computable from public inputs (Section III-B):
    Exploitation from KEV/EPSS at τ; Automatable from AV/AC;
    Technical Impact from C/I/A. Ties broken by descending EPSS, then CVSS,
    then CVE ID, matching the manuscript's tie-break cascade.
    """
    comps = df["cvss_v3_vector"].apply(vector_components)
    automatable = comps.apply(
        lambda c: 1 if (c.get("AV") == "N" and c.get("AC") == "L") else 0)
    ti = comps.apply(
        lambda c: sum({"N": 0, "L": 1, "H": 2}.get(c.get(x), 0)
                      for x in ("C", "I", "A")))
    exploitation = (
        df["kev_at_tau"].astype(int) * 3
        + (df["epss"] >= 0.1).astype(int)
    )
    tier = exploitation * 10 + automatable * 3 + (ti > 3).astype(int) * 1
    # deterministic tie-break: descending EPSS, then CVSS, then CVE ID
    return (
        tier.to_numpy(dtype=float) * 1e6
        + df["epss"].to_numpy(dtype=float) * 1e3
        + df["cvss_v3_base"].to_numpy(dtype=float)
        - pd.factorize(df["cve_id"])[0] * 1e-9
    )


def score_nist_lev(df: pd.DataFrame) -> np.ndarray:
    """
    NIST IR 8538 LEV score from EPSS history and KEV status.
    Requires EPSS history; included only where the daily archive
    provides the fields. In this pipeline we use the published
    percentile at τ as the LEV proxy and note in the paper that this
    is the public computable subset.
    """
    return df["percentile"].to_numpy(dtype=float)