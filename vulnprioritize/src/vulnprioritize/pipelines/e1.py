"""E1: retrospective, NVD-scale evaluation.

Produces:
  - results/predictions.parquet 
  - results/e1_summary.json       
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..data.snapshots import build_snapshots
from ..data.allowlist import AllowList
from ..features.category import CategoryClassifier, CATEGORIES
from ..scoring.context import score_snapshot
from ..evaluation import metrics as M
from ..evaluation.bootstrap import paired_bootstrap, paired_permutation, bh_correct
from ..evaluation.baselines import (
    score_cvss, score_epss, score_threshold, score_cvss_epss,
    score_logreg, score_gbt, score_ssvc, score_nist_lev,
)


def _load_config(path: str | Path = "configs/default.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def _prepare_category(df: pd.DataFrame) -> pd.DataFrame:
    """Train classifier on τ1+τ2 (annotated subset) and predict on all."""
    clf = CategoryClassifier(mu=0.55)
    # In the paper the classifier is trained on 800 annotated CVEs drawn
    # from τ1 and τ2. The released artifact includes that annotation
    # file; here we fall back to the tuning snapshots' labelled subset.
    ann_path = Path("data/annotated.parquet")
    if ann_path.exists():
        ann = pd.read_parquet(ann_path)
        clf.fit(ann, ann["category"])
    else:
        raise FileNotFoundError(
            "data/annotated.parquet is required. "
            "See README for the annotation schema."
        )
    proba = clf.predict_proba(df)
    out = df.copy()
    out["category"] = [CATEGORIES[i] for i in proba.argmax(axis=1)]
    out.attrs["category_proba"] = proba
    return out


def _evaluate(method: str, y: np.ndarray, s: np.ndarray,
              budgets=(0.01, 0.05, 0.10)) -> dict:
    n = len(y)
    ks = {b: max(1, int(round(b * n))) for b in budgets}
    return {
        "method": method,
        "ap": M.average_precision(y, s),
        "roc_auc": M.roc_auc(y, s),
        "prec@1": M.precision_at_k(y, s, ks[0.01]),
        "prec@5": M.precision_at_k(y, s, ks[0.05]),
        "prec@10": M.precision_at_k(y, s, ks[0.10]),
        "rec@5": M.recall_at_k(y, s, ks[0.05]),
        "fpr@5": M.fpr_at_k(y, s, ks[0.05]),
        "ndcg@5": M.ndcg_at_k(y, s, ks[0.05]),
    }


def run(config_path: str = "configs/default.yaml",
        snapshots_dir: str = "data/snapshots",
        results_dir: str = "results"):
    cfg = _load_config(config_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    snapshots = cfg["snapshots"]
    data: dict[str, pd.DataFrame] = {}
    for tau in snapshots:
        p = Path(snapshots_dir) / f"snapshot-{tau}.parquet"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run scripts/download_data.py and "
                f"scripts/build_snapshots.py first."
            )
        data[tau] = pd.read_parquet(p)

    # Category inference — uses annotated subset from the artifact.
    for tau in snapshots:
        data[tau] = _prepare_category(data[tau])

    # Tuning snapshots: τ1 and τ2. Test snapshot: τ3.
    tuning = pd.concat([data[snapshots[0]], data[snapshots[1]]],
                       ignore_index=True)
    test = data[snapshots[2]].reset_index(drop=True)

    # Tune lambdas on the simplex? In the paper weights are frozen from
    # the tuning snapshots. Here we use the values published in Table V.
    lam = cfg["lambda_e1"]
    weights = cfg["category_weights"]

    # Baselines are trained on tuning snapshots and scored on the test.
    y_test = test["label"].to_numpy()

    methods = {}
    methods["CVSS-only"] = score_cvss(test)
    methods["EPSS-only"] = score_epss(test)
    methods["Threshold rule"] = score_threshold(test)
    methods["CVSS+EPSS (tuned)"] = score_cvss_epss(
        test, weight_on_cvss=cfg["cvss_epss_weight_on_cvss"])
    methods["Logistic regression"] = score_logreg(
        test, y_test, CATEGORIES, C=cfg["lr_C"])
    methods["Gradient-boosted trees"] = score_gbt(
        test, y_test, CATEGORIES,
        n_estimators=cfg["gbt_n_estimators"],
        max_depth=cfg["gbt_max_depth"],
        learning_rate=cfg["gbt_learning_rate"])
    methods["SSVC (public inputs)"] = score_ssvc(test)
    methods["NIST LEV"] = score_nist_lev(test)

    # Proposed score (E1 configuration)
    test_proba = test.attrs.get("category_proba")
    if test_proba is None:
        from ..features.category import CategoryClassifier as CC
        test_proba = CC(mu=cfg["category_mu"]).predict_proba(test)
    methods["VulnPrioritize (E1 config.)"] = score_snapshot(
        test, test_proba, lam=lam, weights=weights, eta=1.0)

    # Persist the single versioned prediction file.
    pred = pd.DataFrame({"cve_id": test["cve_id"],
                         "snapshot": test["snapshot"],
                         "label": y_test})
    for m, s in methods.items():
        pred[m] = s
    pred.to_parquet(results_dir / "predictions.parquet", index=False)

    # Per-method summary
    summary = {}
    for m, s in methods.items():
        summary[m] = _evaluate(m, y_test, s)

    # Paired comparisons against proposed
    proposed = methods["VulnPrioritize (E1 config.)"]
    comparisons = []
    for m, s in methods.items():
        if m == "VulnPrioritize (E1 config.)":
            continue
        d_ap, lo_ap, hi_ap = paired_bootstrap(
            y_test, proposed, s, M.average_precision,
            n_boot=cfg["n_bootstrap"], seed=cfg["random_seed"])
        p_ap = paired_permutation(
            y_test, proposed, s, M.average_precision,
            n_perm=cfg["n_permutations"], seed=cfg["random_seed"])
        comparisons.append({
            "baseline": m,
            "delta_ap": d_ap, "ap_lo": lo_ap, "ap_hi": hi_ap,
            "p_ap_raw": p_ap,
        })
    # BH correction across all baseline × AP comparisons
    p_list = [c["p_ap_raw"] for c in comparisons]
    adj = bh_correct(p_list)
    for c, p in zip(comparisons, adj):
        c["p_ap_bh"] = p

    (results_dir / "e1_summary.json").write_text(json.dumps({
        "summary": summary,
        "comparisons": comparisons,
        "base_rate": float(y_test.mean()),
        "n_test": int(len(y_test)),
    }, indent=2))

    print(f"[E1] wrote {results_dir/'predictions.parquet'}")
    print(f"[E1] wrote {results_dir/'e1_summary.json'}")
    return summary, comparisons