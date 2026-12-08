"""AUROC, AUPRC and Brier score per model and horizon, with paired differences from a reference model."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ..statistics.bootstrap import percentile_interval
from ..statistics.discrimination_metrics import METRICS, bootstrap_distributions, point_estimates, prepare_groups
from .cohort import HORIZONS, Cohort


def discrimination(cohort: Cohort, probs_by_model: Mapping[str, Mapping[int, np.ndarray]],
                   horizons: Sequence[int] = HORIZONS, reference: Optional[str] = None,
                   rows: Optional[np.ndarray] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """AUROC, AUPRC and Brier score with 95% CI per model and horizon, and paired
    differences (model minus reference). ``rows`` restricts the analysis to a subset of scoring hours."""
    mask = np.ones(len(cohort.frame), bool) if rows is None else np.asarray(rows, bool)
    patient = cohort.patient[mask]
    table, store = [], {}
    for name, probs in probs_by_model.items():
        for h in horizons:
            if h not in probs:
                continue
            p, y = np.asarray(probs[h], float)[mask], cohort.labels(h)[mask]
            point = point_estimates(p, y)
            groups = prepare_groups(p, y, patient, len(cohort.subjects))
            parts = [bootstrap_distributions(groups, cohort.weights[:, s:s + 100])
                     for s in range(0, cohort.weights.shape[1], 100)]
            reps = {k: np.concatenate([q[k] for q in parts]) for k in METRICS}
            store[(name, h)] = (point, reps)
            for k in METRICS:
                table.append({"model": name, "horizon_hours": h, "metric": k, "estimate": point[k],
                              **percentile_interval(reps[k]), "n_rows": int(mask.sum()),
                              "n_positive_rows": int(y.sum()),
                              "n_stays": int(cohort.frame.loc[mask, "stay_id"].nunique())})
    paired = []
    if reference is not None:
        for (name, h), (point, reps) in store.items():
            if name == reference or (reference, h) not in store:
                continue
            p0, r0 = store[(reference, h)]
            for k in ("AUROC", "AUPRC"):
                paired.append({"model": name, "reference": reference, "horizon_hours": h, "metric": k,
                               "difference": point[k] - p0[k], **percentile_interval(reps[k] - r0[k])})
    return pd.DataFrame(table), pd.DataFrame(paired)
