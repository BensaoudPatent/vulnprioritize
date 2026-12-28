"""Vulnerability propagation graph G_v (Section III-G)."""

from __future__ import annotations

import networkx as nx

from .privilege import CVSSVector, privilege_pre, privilege_post, is_network

EPS = 1e-4


def q(x: dict) -> float:
    """Eq. 10: q(x) = min(1, max(S_epss(x), K(x), ε))."""
    return min(1.0, max(
        float(x.get("epss", 0.0)),
        1.0 if x.get("kev", False) else 0.0,
        EPS,
    ))


def can_follow(x: dict, y: dict) -> bool:
    """Edge condition (Section III-G)."""
    if x["service"] == y["service"]:
        pass  # (a) allowed within service
    elif not is_network(CVSSVector.from_string(y.get("vector", ""))):
        return False
    vx = CVSSVector.from_string(x.get("vector", ""))
    vy = CVSSVector.from_string(y.get("vector", ""))
    return privilege_post(vx) >= privilege_pre(vy)


def build_instance_graph(instances: list[dict],
                         service_edges: list[tuple[str, str]],
                         service_weights: dict[tuple[str, str], float]):
    """
    Build G_v = (X, E_v, w).
    - instances: list of dicts with keys {id, service, vector, epss, kev}
    - service_edges: list of directed (s, t) where t depends on s
    - service_weights: dict {(s, t): ω_st ∈ (0, 1]}
    """
    G = nx.DiGraph()
    by_service: dict[str, list[dict]] = {}
    for x in instances:
        G.add_node(x["id"], **x)
        by_service.setdefault(x["service"], []).append(x)

    pairs = set(service_edges) | {(s, s) for s in by_service}
    for (s, t) in pairs:
        for x in by_service.get(s, []):
            for y in by_service.get(t, []):
                if x["id"] == y["id"]:
                    continue
                if not can_follow(x, y):
                    continue
                w = service_weights.get((s, t), 1.0) * q(y)
                G.add_edge(x["id"], y["id"], weight=w)

    return G