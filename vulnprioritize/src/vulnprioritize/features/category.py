"""Hybrid rule-based + Random Forest category classifier (Eq. 4)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


CATEGORIES = [
    "Database", "API", "Container", "Authentication",
    "Web", "Network", "System", "Other",
]

# Simple keyword rules for the rule-based half of the hybrid classifier.
RULES: dict[str, list[str]] = {
    "Database":     ["postgresql", "mysql", "mongodb", "redis", "sql", "mariadb", "oracle"],
    "API":          ["fastapi", "flask", "django", "rest", "graphql", "express", "api"],
    "Container":    ["docker", "kubernetes", "containerd", "podman", "runc"],
    "Authentication": ["keycloak", "oauth", "openid", "saml", "ldap", "active_directory"],
    "Web":          ["nginx", "apache", "http_server", "iis", "tomcat"],
    "Network":      ["openssl", "openssh", "curl", "libssl", "kernel_tcp"],
    "System":       ["systemd", "glibc", "kernel", "linux"],
}

DEFAULT_WEIGHTS = {
    "Database": 3.0, "API": 2.7, "Container": 2.5, "Authentication": 2.5,
    "Web": 2.0, "Network": 2.0, "System": 2.0, "Other": 1.0,
}


def _cpe_products(cpe_configs: list) -> list[str]:
    out = []
    stack = [cpe_configs]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, str):
            for m in re.finditer(r"cpe:2\.3:[aoh]:([^:]+):([^:]+)", node):
                out.append(f"{m.group(1)}:{m.group(2)}".lower())
    return out


@dataclass
class CategoryClassifier:
    mu: float = 0.55
    rf: Pipeline | None = None
    classes_: list[str] | None = None

    def _rule_distribution(self, description: str,
                           cpe_configs: list) -> np.ndarray:
        text = description.lower()
        cpes = " ".join(_cpe_products(cpe_configs))
        mass = np.zeros(len(CATEGORIES), dtype=float)
        for i, cat in enumerate(CATEGORIES):
            for kw in RULES.get(cat, []):
                if kw in text or kw in cpes:
                    mass[i] += 1.0
        if mass.sum() == 0:
            mass[CATEGORIES.index("Other")] = 1.0
        return mass / mass.sum()

    def _features(self, df) -> np.ndarray:
        """Combined text column: description + CPE products."""
        return (
            df["description"].fillna("")
            + " "
            + df["cpe_configs"].apply(
                lambda c: " ".join(_cpe_products(c))
            ).fillna("")
        ).to_numpy()

    def fit(self, df, y: Iterable[str]):
        self.rf = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, stop_words="english")),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=25, n_jobs=-1, random_state=42,
            )),
        ])
        self.rf.fit(self._features(df), list(y))
        self.classes_ = list(self.rf.classes_)
        return self

    def predict_proba(self, df) -> np.ndarray:
        """Return an (n, K) matrix over the canonical CATEGORIES order."""
        X = self._features(df)
        ml = self.rf.predict_proba(X)
        # Align column order to CATEGORIES
        ml_aligned = np.zeros((len(df), len(CATEGORIES)))
        for j, c in enumerate(self.classes_):
            ml_aligned[:, CATEGORIES.index(c)] = ml[:, j]

        rule = np.stack([
            self._rule_distribution(r["description"], r["cpe_configs"])
            for _, r in df.iterrows()
        ])
        return self.mu * rule + (1.0 - self.mu) * ml_aligned

    def predict(self, df) -> np.ndarray:
        p = self.predict_proba(df)
        return np.array([CATEGORIES[i] for i in p.argmax(axis=1)])

    @staticmethod
    def category_prior(p_i: np.ndarray,
                       weights: dict[str, float] | None = None) -> float:
        """Eq. 7: â_i = Σ_c p_ic · (a_c − 1) / 2 ∈ [0, 1]."""
        w = weights or DEFAULT_WEIGHTS
        a = np.array([w[c] for c in CATEGORIES])
        return float(np.sum(p_i * (a - 1.0) / 2.0))