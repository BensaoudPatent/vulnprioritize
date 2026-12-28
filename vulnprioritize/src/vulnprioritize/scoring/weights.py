"""Architectural weights (Table III) and score weights (Table V)."""

CATEGORY_WEIGHTS: dict[str, float] = {
    "Database": 3.0,
    "API": 2.7,
    "Container": 2.5,
    "Authentication": 2.5,
    "Web": 2.0,
    "Network": 2.0,
    "System": 2.0,
    "Other": 1.0,
}

CATEGORIES: list[str] = list(CATEGORY_WEIGHTS.keys())

# λ selected by grid search on the tuning snapshots (Table V, E1 config).
DEFAULT_LAMBDA: dict[str, float] = {
    "cvss": 0.35,
    "dep":  0.25,
    "epss": 0.40,
    "prop": 0.00,  # E1: λ4 = 0
}

# Empirical prior baseline (Section III-F).
def empirical_prior(kev_rates: dict[str, float]) -> dict[str, float]:
    """â_c^emp = 1 + 2 · minmax(KEV rate) over tuning snapshots."""
    vals = list(kev_rates.values())
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return {c: 1.0 + 2.0 * (kev_rates[c] - lo) / span for c in kev_rates}