"""Platt scaling of the risk outputs with the frozen calibrators.

Calibration does not change the ranking of the scores. It is used for the
calibration analyses and the decision curves only, never for the alarm rule.
"""
from __future__ import annotations

import numpy as np

PROBABILITY_CLIP = 1e-6


def platt_apply(probability: np.ndarray, intercept: float, slope: float) -> np.ndarray:
    from scipy.special import expit, logit

    p = np.clip(np.asarray(probability, dtype=np.float64), PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
    return np.clip(expit(intercept + slope * logit(p)), 0.0, 1.0)
