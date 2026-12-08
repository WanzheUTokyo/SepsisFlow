"""Calibration: Platt scaling on the development cohort, then observed-to-expected ratio, slope and intercepts."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.sparse import coo_matrix
from scipy.special import expit

from sepsisflow.models.risk_branch.calibration import PROBABILITY_CLIP

from ..statistics.bootstrap import percentile_interval
from .cohort import Cohort

CALIBRATION_NAMES = ("calibration_slope", "calibration_intercept_joint", "calibration_intercept_slope_fixed_1")


def platt_fit(probability: np.ndarray, label: np.ndarray) -> tuple[float, float]:
    """Platt scaling on the logit of the clipped probability; returns (intercept, slope)."""
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression

    p = np.clip(np.asarray(probability, dtype=np.float64), PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(logit(p).reshape(-1, 1), np.asarray(label).astype(int))
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def fit_grouped(x, counts, positive) -> dict:
    """Logistic calibration of grouped data: slope, joint intercept, and intercept with the slope fixed at 1."""
    take = counts > 0
    x, counts, positive = x[take], counts[take], positive[take]
    n = counts.sum()
    out = {k: np.nan for k in CALIBRATION_NAMES}
    if n == 0 or positive.sum() <= 0 or positive.sum() >= n or len(x) < 2:
        return out
    center = np.dot(x, counts) / n
    scale = np.sqrt(np.dot((x - center) ** 2, counts) / n)
    if scale < 1e-10:
        return out
    design = np.column_stack([np.ones(len(x)), (x - center) / scale])

    def fun(beta):
        eta = design @ beta
        value = float(np.sum(counts * np.logaddexp(0, eta) - positive * eta) / n)
        return value, design.T @ (counts * expit(eta) - positive) / n

    def hess(beta):
        p = expit(design @ beta)
        return (design.T * (counts * p * (1 - p))) @ design / n

    fit = minimize(fun, [0.0, 1.0], jac=True, hess=hess, method="trust-exact", options={"gtol": 1e-9, "maxiter": 100})
    stable = (np.isfinite(fit.x).all() and np.linalg.norm(fun(fit.x)[1], ord=np.inf) < 1e-7
              and np.linalg.cond(hess(fit.x)) < 1e10 and np.max(np.abs(fit.x)) < 100)
    if stable:
        slope = float(fit.x[1] / scale)
        out["calibration_slope"] = slope
        out["calibration_intercept_joint"] = float(fit.x[0] - slope * center)
    try:
        out["calibration_intercept_slope_fixed_1"] = float(brentq(
            lambda a: np.sum(counts * expit(x + a) - positive) / n,
            -max(100, float(x.max()) + 40), max(100, float(-x.min()) + 40)))
    except ValueError:
        pass
    return out


def calibration(cohort: Cohort, probs_by_model: Mapping[str, Mapping[int, np.ndarray]],
                horizons: Sequence[int] = (24,), bootstrap: bool = False) -> pd.DataFrame:
    """Observed-to-expected ratio (with CI), calibration slope and intercepts of calibrated probabilities."""
    rows = []
    n_sub = len(cohort.subjects)
    for name, probs in probs_by_model.items():
        for h in horizons:
            if h not in probs:
                continue
            p = np.clip(np.asarray(probs[h], float), 1e-6, 1 - 1e-6)
            y = cohort.labels(h)
            x = np.log(p / (1 - p))
            unique, inverse = np.unique(x, return_inverse=True)
            if bootstrap:
                shape = (len(unique), n_sub)
                counts = coo_matrix((np.ones(len(y)), (inverse, cohort.patient)), shape=shape).tocsr()
                positive = coo_matrix((y, (inverse, cohort.patient)), shape=shape).tocsr()
                point = fit_grouped(unique, np.asarray(counts.sum(axis=1)).ravel(),
                                    np.asarray(positive.sum(axis=1)).ravel())
                reps = {k: np.full(cohort.weights.shape[1], np.nan) for k in CALIBRATION_NAMES}
                for start in range(0, cohort.weights.shape[1], 100):
                    w = cohort.weights[:, start:start + 100]
                    c, q = counts @ w, positive @ w
                    for j in range(w.shape[1]):
                        values = fit_grouped(unique, c[:, j], q[:, j])
                        for k in CALIBRATION_NAMES:
                            reps[k][start + j] = values[k]
            else:
                point = fit_grouped(unique, np.bincount(inverse).astype(float), np.bincount(inverse, weights=y))
                reps = None
            oe_rep = (np.bincount(cohort.patient, weights=y, minlength=n_sub) @ cohort.weights) / \
                     (np.bincount(cohort.patient, weights=p, minlength=n_sub) @ cohort.weights)
            row = {"model": name, "horizon_hours": h, "O_over_E": float(y.sum() / p.sum()),
                   **{f"O_over_E_{k}": v for k, v in percentile_interval(oe_rep).items()}}
            for k in CALIBRATION_NAMES:
                row[k] = point[k]
                if reps is not None:
                    row.update({f"{k}_{kk}": vv for kk, vv in percentile_interval(reps[k]).items()})
            rows.append(row)
    return pd.DataFrame(rows)
