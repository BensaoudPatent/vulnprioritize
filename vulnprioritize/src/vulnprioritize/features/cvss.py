"""CVSS v3.x normalization and vector parsing."""

from __future__ import annotations


def normalize_cvss(score: float | None) -> float:
    """Eq. 5: Ŝ_cvss = S_cvss / 10 ∈ [0, 1]."""
    if score is None:
        return 0.0
    return max(0.0, min(1.0, float(score) / 10.0))


def vector_components(vector: str) -> dict[str, str]:
    """Parse 'CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H'."""
    if not vector or not vector.startswith("CVSS:3"):
        return {}
    parts = vector.split("/")
    return dict(p.split(":") for p in parts[1:] if ":" in p)