"""Alarm rule: one alarm per stay, at the first scoring hour whose risk reaches the threshold."""
from __future__ import annotations

import numpy as np


def first_alarms(stay_id: np.ndarray, order_within_stay: np.ndarray, risk: np.ndarray, threshold: float) -> dict:
    """Index of the first scoring row of each stay whose risk reaches the threshold.

    Returns {stay_id: row index}; stays that never reach the threshold are absent.
    """
    stay_id = np.asarray(stay_id)
    order = np.lexsort((np.asarray(order_within_stay), stay_id))
    hit = order[np.asarray(risk, dtype=np.float64)[order] >= float(threshold)]
    stays, first = np.unique(stay_id[hit], return_index=True)
    return dict(zip(stays.tolist(), hit[first].tolist()))
