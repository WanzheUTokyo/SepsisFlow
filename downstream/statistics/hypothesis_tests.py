"""Tests on paired bootstrap differences and adjustment for multiple comparisons."""
from __future__ import annotations

import numpy as np


def paired_bootstrap_p(difference_replicates) -> float:
    """Two-sided p value of a paired bootstrap difference:
    2 x min((1 + #{d <= 0}) / (B + 1), (1 + #{d >= 0}) / (B + 1)), capped at 1."""
    d = np.asarray(difference_replicates, float)
    d = d[np.isfinite(d)]
    b = len(d)
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (b + 1), (1 + (d >= 0).sum()) / (b + 1))))


def holm_adjust(p_values) -> np.ndarray:
    """Holm step-down adjustment of a family of p values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted
