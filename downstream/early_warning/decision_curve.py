"""Decision-curve analysis: net benefit over threshold probabilities (decision unit: scoring hour)."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..statistics.bootstrap import percentile_interval
from .cohort import Cohort

DCA_GRID = np.round(np.arange(1, 51) / 100, 2)
DCA_CI_THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.30)


def decision_curve(cohort: Cohort, probs_by_model: Mapping[str, Mapping[int, np.ndarray]],
                   horizons: Sequence[int] = (24,), reference: Optional[str] = None,
                   grid=DCA_GRID, ci_thresholds=DCA_CI_THRESHOLDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Net benefit of calibrated probabilities over threshold probabilities (decision unit: scoring hour).

    Returns the curve on ``grid`` and, at ``ci_thresholds``, intervals for each model, for the
    difference from treat-all and for the paired difference from ``reference``.
    """
    patient, n_sub = cohort.patient, len(cohort.subjects)
    n_rows_rep = np.bincount(patient, minlength=n_sub).astype(float) @ cohort.weights
    curve, intervals = [], []
    for h in horizons:
        y = cohort.labels(h)
        n, prev = len(y), y.mean()
        y_pos_rep = np.bincount(patient, weights=y, minlength=n_sub) @ cohort.weights
        for pt in grid:
            odds = pt / (1 - pt)
            curve.append({"horizon_hours": h, "model": "treat_all", "threshold": pt,
                          "net_benefit": prev - (1 - prev) * odds})
            curve.append({"horizon_hours": h, "model": "treat_none", "threshold": pt, "net_benefit": 0.0})
        reps = {}
        for name, probs in probs_by_model.items():
            if h not in probs:
                continue
            prob = np.asarray(probs[h], float)
            for pt in grid:
                odds = pt / (1 - pt)
                pos = prob >= pt
                tp, fp = float((pos & (y == 1)).sum()), float((pos & (y == 0)).sum())
                curve.append({"horizon_hours": h, "model": name, "threshold": pt, "net_benefit": tp / n - fp / n * odds,
                              "tp": tp, "fp": fp, "n": n})
            for pt in ci_thresholds:
                odds = pt / (1 - pt)
                pos = prob >= pt
                tp_rep = np.bincount(patient, weights=(pos & (y == 1)).astype(float), minlength=n_sub) @ cohort.weights
                fp_rep = np.bincount(patient, weights=(pos & (y == 0)).astype(float), minlength=n_sub) @ cohort.weights
                nb_rep = tp_rep / n_rows_rep - fp_rep / n_rows_rep * odds
                nb = float((pos & (y == 1)).sum()) / n - float((pos & (y == 0)).sum()) / n * odds
                all_rep = y_pos_rep / n_rows_rep - (1 - y_pos_rep / n_rows_rep) * odds
                reps[(name, pt)] = (nb, nb_rep)
                intervals.append({"horizon_hours": h, "model": name, "threshold": pt, "net_benefit": nb,
                                  **percentile_interval(nb_rep), "treat_all_net_benefit": prev - (1 - prev) * odds,
                                  **{f"vs_treat_all_{k}": v for k, v in percentile_interval(nb_rep - all_rep).items()}})
        if reference is not None:
            for (name, pt), (nb, rep) in reps.items():
                if name == reference or (reference, pt) not in reps:
                    continue
                nb0, rep0 = reps[(reference, pt)]
                intervals.append({"horizon_hours": h, "model": f"{name}_minus_{reference}", "threshold": pt,
                                  "net_benefit": nb - nb0, **percentile_interval(rep - rep0)})
    return pd.DataFrame(curve), pd.DataFrame(intervals)
