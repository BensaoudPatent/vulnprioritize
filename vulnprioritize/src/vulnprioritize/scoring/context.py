"""Context-aware scoring (Eqs. 7–8)."""

from __future__ import annotations

from typing import Iterable

import networkx as nx
import numpy as np

from .weights import CATEGORIES, CATEGORY_WEIGHTS, DEFAULT_LAMBDA


def category_prior(p_i: np.ndarray,
                   weights: dict[str, float] | None = None) -> float:
    """Eq. 7: expected normalized category weight under soft distribution."""
    w = weights or CATEGORY_WEIGHTS
    a = np.array([w[c] for c in CATEGORIES])
    return float(np.sum(p_i * (a - 1.0) / 2.0))


def graph_dependency(service: str,
                     service_graph: nx.DiGraph,
                     service_weights: dict[tuple[str, str], float],
                     criticality: dict[str, float]) -> float:
    """
    Ĉ(s) = Σ_t π(s, t) κ_t / Σ_t κ_t   (Eq. 7)
    where π(s, t) is the strongest dependency path product.
    """
    if not service_graph.nodes:
        return 0.0
    total = sum(criticality.get(t, 0.0) for t in service_graph.nodes)
    if total <= 0:
        return 0.0
    num = 0.0
    for t in service_graph.nodes:
        pi = _strongest_path(service, t, service_graph, service_weights)
        num += pi * criticality.get(t, 0.0)
    return num / total


def _strongest_path(s: str, t: str, G: nx.DiGraph,
                    weights: dict[tuple[str, str], float]) -> float:
    if s == t:
        return 1.0
    H = nx.DiGraph()
    for u, v in G.edges():
        w = weights.get((u, v), 1.0)
        H.add_edge(u, v, cost=-np.log(max(w, 1e-9)))
    try:
        length = nx.shortest_path_length(H, s, t, weight="cost")
        return float(np.exp(-length))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return 0.0


def dependency_impact(a_hat: float, c_hat: float, eta: float) -> float:
    """Eq. 7: Î_dep = η · â + (1 − η) · Ĉ. η=1 in E1; η tuned in E2."""
    return eta * a_hat + (1.0 - eta) * c_hat


def final_score(s_cvss: float, i_dep: float, e_hat: float, pi_hat: float,
                lam: dict[str, float] | None = None) -> float:
    """Eq. 8: Φ = λ1 Ŝ_cvss + λ2 Î_dep + λ3 Ê + λ4 Π̂."""
    lam = lam or DEFAULT_LAMBDA
    return (
        lam["cvss"] * s_cvss
        + lam["dep"] * i_dep
        + lam["epss"] * e_hat
        + lam["prop"] * pi_hat
    )


def score_snapshot(df,
                   category_proba: np.ndarray,
                   lam: dict[str, float] | None = None,
                   weights: dict[str, float] | None = None,
                   service_graph: nx.DiGraph | None = None,
                   service_weights: dict[tuple[str, str], float] | None = None,
                   criticality: dict[str, float] | None = None,
                   eta: float = 1.0,
                   propagation_exposure: np.ndarray | None = None):
    """Vectorized score for an entire snapshot (E1 by default)."""
    lam = lam or DEFAULT_LAMBDA
    n = len(df)
    s_cvss = np.array([max(0.0, min(1.0, float(x) / 10.0))
                       for x in df["cvss_v3_base"].to_numpy()])
    e_hat = np.clip(df["percentile"].to_numpy(dtype=float), 0.0, 1.0)
    a_hat = np.array([category_prior(category_proba[i], weights)
                      for i in range(n)])
    if service_graph is None:
        i_dep = a_hat  # η = 1
    else:
        c_hat = np.array([
            graph_dependency(s, service_graph,
                             service_weights or {}, criticality or {})
            for s in df["service"].to_numpy()
        ])
        i_dep = eta * a_hat + (1.0 - eta) * c_hat
    pi_hat = (np.zeros(n) if propagation_exposure is None
              else np.asarray(propagation_exposure, dtype=float))
    return (
        lam["cvss"] * s_cvss
        + lam["dep"] * i_dep
        + lam["epss"] * e_hat
        + lam["prop"] * pi_hat
    )