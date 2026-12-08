"""Discrimination metrics and their bootstrap distributions.

``bootstrap_distributions`` gives the exact AUROC, AUPRC and Brier score of
every bootstrap replicate from sparse counts per score value and patient, which
keeps 2,000 replicates of several hundred thousand hourly scores tractable.
``bootstrap_auroc`` gives the AUROC of every replicate as a tie-aware
Mann-Whitney statistic under the multiplicities of the replicate.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS = ("AUROC", "AUPRC", "Brier")


def point_estimates(p, y) -> dict:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    both = len(np.unique(y)) == 2
    return {"AUROC": float(roc_auc_score(y, p)) if both else np.nan,
            "AUPRC": float(average_precision_score(y, p)) if both else np.nan,
            "Brier": float(np.mean((p - y) ** 2)) if len(y) else np.nan}


def prepare_groups(p, y, patient, n_subjects):
    """Sparse positive / negative counts per (descending score group, patient)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    patient = np.asarray(patient, dtype=np.int64)
    scores, group = np.unique(p, return_inverse=True)
    group = len(scores) - 1 - group
    shape = (len(scores), n_subjects)
    positive, negative = y == 1, y == 0
    pos = coo_matrix((np.ones(positive.sum()), (group[positive], patient[positive])), shape=shape).tocsr()
    neg = coo_matrix((np.ones(negative.sum()), (group[negative], patient[negative])), shape=shape).tocsr()
    count = np.bincount(patient, minlength=n_subjects).astype(float)
    square = np.bincount(patient, weights=(p - y) ** 2, minlength=n_subjects)
    return pos, neg, count, square


def bootstrap_distributions(groups, weights) -> dict:
    """Exact AUROC, AUPRC and Brier score of every bootstrap replicate
    (a patient's multiplicity replicates all of that patient's rows)."""
    pos, neg, count, square = groups
    w = np.asarray(weights, dtype=float)
    n = w.shape[1]
    if pos.shape[0] == 0:
        return {metric: np.full(n, np.nan) for metric in METRICS}
    tp_bin, fp_bin = pos @ w, neg @ w
    tp, fp = np.cumsum(tp_bin, axis=0), np.cumsum(fp_bin, axis=0)
    pp, nn = tp[-1], fp[-1]
    valid = (pp > 0) & (nn > 0)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    ap = np.divide(np.sum(precision * tp_bin, axis=0), pp, out=np.full(n, np.nan), where=valid)
    auc = np.divide(np.sum(fp_bin * (tp - 0.5 * tp_bin), axis=0), pp * nn, out=np.full(n, np.nan), where=valid)
    total = count @ w
    brier = np.divide(square @ w, total, out=np.full(n, np.nan), where=total > 0)
    return {"AUROC": auc, "AUPRC": ap, "Brier": brier}


def score_groups(score: np.ndarray) -> tuple[np.ndarray, int]:
    """Group index of every score in ascending order of the score; tied scores share a group.

    Returns (group [n], number of groups).
    """
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    grp = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])])
    g = np.empty(len(score), np.int64)
    g[order] = grp
    return g, int(grp[-1]) + 1


def weighted_auroc(label: np.ndarray, group: np.ndarray, n_groups: int, weight: np.ndarray) -> float:
    """Tie-aware Mann-Whitney AUROC under non-negative weights (NaN when a class has no weight)."""
    P = np.bincount(group, weights=weight * label, minlength=n_groups)
    N = np.bincount(group, weights=weight * (1 - label), minlength=n_groups)
    cn = np.cumsum(N) - N
    wp, wn = P.sum(), N.sum()
    if wp == 0 or wn == 0:
        return np.nan
    return float((P * (cn + 0.5 * N)).sum() / (wp * wn))


def bootstrap_auroc(score: np.ndarray, label: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUROC of every bootstrap replicate. ``weights`` [n, repeats] holds the multiplicity of each row."""
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    group, n_groups = score_groups(score)
    return np.array([weighted_auroc(label, group, n_groups, weights[:, b].astype(np.float64))
                     for b in range(weights.shape[1])])
