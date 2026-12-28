"""Exposure Π(x) and top-K paths (Eqs. 11–12)."""

from __future__ import annotations

import networkx as nx
import numpy as np

from .graph import q

EPS = 1e-4


def compute_exposure(G_v: nx.DiGraph,
                     entry_instances: list[str],
                     target_instances: list[str],
                     criticality: dict[str, float],
                     K: int = 20):
    """
    Return (Pi, Pi_hat, top_K_paths).

    Pi(x) = f(x) · b(x)  (Eq. 11)
    where f = best product from super-source to x and
    b = best product from x to super-sink.
    Pi_hat(x) = Pi(x) / max Pi.
    """
    G = G_v.copy()
    s0, tstar = "__s0__", "__tstar__"
    G.add_node(s0, is_super=True)
    G.add_node(tstar, is_super=True)

    for xid in entry_instances:
        G.add_edge(s0, xid, weight=q(G.nodes[xid]))

    for xid in target_instances:
        srv = G.nodes[xid]["service"]
        G.add_edge(xid, tstar, weight=criticality.get(srv, 0.5))

    for u, v, d in G.edges(data=True):
        w = max(d.get("weight", 1.0), EPS)
        d["neg_log_w"] = -np.log(w)

    df = nx.single_source_dijkstra_path_length(
        G, s0, weight="neg_log_w")
    db = nx.single_source_dijkstra_path_length(
        G.reverse(), tstar, weight="neg_log_w")

    Pi: dict[str, float] = {}
    for xid in G_v.nodes:
        f = df.get(xid, np.inf)
        b = db.get(xid, np.inf)
        Pi[xid] = 0.0 if (np.isinf(f) or np.isinf(b)) else float(
            np.exp(-(f + b)))

    max_pi = max(Pi.values()) if Pi else 1.0
    Pi_hat = ({k: v / max_pi for k, v in Pi.items()} if max_pi > 0 else Pi)

    try:
        top_k = list(nx.shortest_simple_paths(
            G, s0, tstar, weight="neg_log_w"))[:K]
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        top_k = []

    return Pi, Pi_hat, top_k