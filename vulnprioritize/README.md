# VulnPrioritize

Context-aware vulnerability prioritization for cloud-native systems.

Implements the methodology described in "VulnPrioritize: Multi-Model
vulnerability assessment with contextual dependency and attack path
analysis for cloud security".

## What this repository contains

- Data acquisition (Algorithm 1): snapshot-frozen NVD, EPSS and KEV
  records for rolling-origin snapshots.
- Category inference (Eq. 4): hybrid rule-based + Random Forest
  classifier over CPE tokens and TF-IDF descriptions.
- Context-aware scoring (Eqs. 5–8): CVSS severity, EPSS percentile,
  category prior, graph dependency, propagation exposure.
- Propagation analysis (Eqs. 9–12): CVSS-derived privilege model,
  Dijkstra over -log edge weights, Yen's top-K paths.
- Evaluation: AP, ROC-AUC, top-k precision/recall/FPR/NDCG, paired
  bootstrap, paired permutation, Benjamini–Hochberg, DeLong.
- Baselines: CVSS-only, EPSS-only, threshold rule, CVSS+EPSS,
  logistic regression, gradient-boosted trees, SSVC, NIST LEV.

## Quick start

'''bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make data            # download NVD, EPSS, KEV archives
make snapshots       # Algorithm 1: build snapshot-frozen candidate sets
make category        # train the hybrid category classifier
make e1              # NVD-scale evaluation (E1)
make e2              # deployment study (E2) - needs testbed artifacts
make tables          # regenerate Tables from results/predictions.parquet
make test