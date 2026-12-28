"""E2: deployment study on the instrumented microservice testbed.

E2 requires external artifacts supplied by the deployment:
  - Kubernetes manifests / service-mesh telemetry  → service_edges, weights
  - Trivy scan output                              → vulnerability instances
  - MulVAL reference paths                          → reference paths
  - practitioner rankings                           → reference ranking

The pipeline below loads them from `data/e2/` and produces agreement
metrics and remediation curves against the independent references.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import yaml

from ..propagation import build_instance_graph, compute_exposure
from ..scoring.context import score_snapshot
from ..evaluation import metrics as M


def _load_json(path: Path):
    return json.loads(path.read_text())


def _load_e2_artifacts(dir_: str | Path) -> dict:
    d = Path(dir_)
    return {
        "instances": pd.read_parquet(d / "instances.parquet"),
        "service_edges": _load_json(d / "service_edges.json"),
        "service_weights": {
            tuple(k.split("->")): float(v)
            for k, v in _load_json(d / "service_weights.json").items()
        },
        "criticality": _load_json(d / "criticality.json"),
        "reference_paths": _load_json(d / "reference_paths.json"),
        "practitioner_ranking": pd.read_parquet(
            d / "practitioner_ranking.parquet"),
    }


def _service_graph(art: dict) -> nx.DiGraph:
    G = nx.DiGraph()
    for (s, t) in art["service_edges"]:
        G.add_edge(s, t, weight=art["service_weights"].get((s, t), 1.0))
    return G


def _path_recall_precision(top_paths, reference_paths, K):
    """Match definition from Section IV-H: ordered service sequence and
    vulnerability-instance set must coincide; many-to-many not counted."""
    def _key(p):
        # p is a list of dicts (service, cve_id) from compute_exposure
        return tuple((n["service"], n["cve_id"]) for n in p)

    ref_keys = {_key(p) for p in reference_paths}
    cand_keys = [_key(p) for p in top_paths[:K]]
    matched = [k for k in cand_keys if k in ref_keys]
    return (len(matched) / len(ref_keys) if ref_keys else 0.0,
            len(matched) / max(1, len(cand_keys)))


def run(config_path: str = "configs/default.yaml",
        e2_dir: str = "data/e2",
        results_dir: str = "results"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    art = _load_e2_artifacts(e2_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    instances = art["instances"].to_dict("records")
    G_v = build_instance_graph(instances,
                               art["service_edges"],
                               art["service_weights"])

    entry_ids = [x["id"] for x in instances if x.get("entry", False)]
    target_ids = [x["id"] for x in instances if x.get("target", False)]

    Pi, Pi_hat, top_k = compute_exposure(
        G_v, entry_ids, target_ids, art["criticality"], K=20)

    path_metrics = {}
    for K in (5, 10, 20):
        r, p = _path_recall_precision(top_k, art["reference_paths"], K)
        path_metrics[K] = {"recall": r, "precision": p}

    # Practitioner ranking agreement
    practitioner = art["practitioner_ranking"].set_index("cve_id")
    proposed = np.array([Pi_hat.get(c, 0.0) for c in practitioner.index])
    ndcg = M.ndcg_at_k(practitioner["label"].to_numpy(),
                       proposed, k=20)

    # Remediation curve against the independent reference
    ref_total = len(art["reference_paths"])
    remaining = {}
    order = np.argsort(-proposed)
    for k in (5, 10, 20):
        patched = set(practitioner.index[order[:k]])
        rem = sum(
            1 for rp in art["reference_paths"]
            if not any(n["cve_id"] in patched for n in rp)
        )
        remaining[k] = rem

    out = {
        "path_metrics": path_metrics,
        "practitioner_ndcg@20": ndcg,
        "remaining_reference_paths": remaining,
        "reference_path_count": ref_total,
    }
    (results_dir / "e2_summary.json").write_text(json.dumps(out, indent=2))
    print(f"[E2] wrote {results_dir/'e2_summary.json'}")
    return out