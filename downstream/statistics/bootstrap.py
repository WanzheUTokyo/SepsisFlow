"""Bootstrap by patient.

Hourly scores of one patient are not independent, so every resampling draws
whole patients (or whole hospitals). A replicate is stored as the number of
times each unit was drawn. One matrix of such multiplicities is shared by all
models of an analysis, which pairs their differences on the same replicates.
Confidence intervals are 95% percentile intervals.
"""
from __future__ import annotations

import numpy as np

SEED = 42
REPEATS = 2000


def bootstrap_multiplicities(n_units: int, seed: int = SEED, repeats: int = REPEATS) -> np.ndarray:
    """[n_units, repeats] integer multiplicities: each replicate draws n_units units with replacement.

    Units are patients (rows follow the sorted patient identifiers) or, for the
    hospital bootstrap of the external validation, hospitals.
    """
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [np.bincount(rng.integers(n_units, size=n_units), minlength=n_units) for _ in range(repeats)]
    ).astype(np.int32)


def percentile_interval(values) -> dict:
    """95% percentile interval over the finite replicates."""
    values = np.asarray(values, dtype=float)
    good = values[np.isfinite(values)]
    bounds = np.quantile(good, [0.025, 0.975], method="linear") if len(good) else [np.nan, np.nan]
    return {"ci_lower": float(bounds[0]), "ci_upper": float(bounds[1]),
            "valid_replicates": int(len(good)), "invalid_replicates": int(values.size - len(good))}


class PatientBootstrap:
    """Apply one shared patient-count matrix to any stay-level statistic."""

    def __init__(self, subjects, weights):
        self.subjects = np.asarray(subjects)
        self.weights = np.asarray(weights)
        if self.subjects.ndim != 1 or not np.all(self.subjects[:-1] < self.subjects[1:]):
            raise ValueError("subjects must be unique and sorted")
        if self.weights.ndim != 2 or self.weights.shape[0] != len(self.subjects):
            raise ValueError("weights must have shape (patients, repeats)")
        self.repeats = self.weights.shape[1]

    def positions(self, table):
        ids = table.subject_id.to_numpy()
        pos = np.searchsorted(self.subjects, ids)
        if (pos >= len(self.subjects)).any() or not np.array_equal(self.subjects[pos], ids):
            raise ValueError("Table contains a patient outside the bootstrap population")
        return pos

    def sum(self, table, values):
        agg = np.bincount(self.positions(table), weights=np.asarray(values, float), minlength=len(self.subjects))
        return agg @ self.weights

    def ratio(self, table, num, den, scale=1.0):
        n, d = self.sum(table, num), self.sum(table, den)
        return np.divide(n * scale, d, out=np.full(self.repeats, np.nan), where=d > 0)

    def quantile(self, table, values, q=0.5):
        """Linear sample quantile under integer-multiplicity replication."""
        values = np.asarray(values, float)
        take = np.flatnonzero(np.isfinite(values))
        if not len(take):
            return np.full(self.repeats, np.nan)
        order = take[np.argsort(values[take], kind="stable")]
        val = values[order]
        pos = self.positions(table)[order]
        result = np.full(self.repeats, np.nan)
        for start in range(0, self.repeats, 100):
            stop = min(start + 100, self.repeats)
            cumulative = np.cumsum(self.weights[pos, start:stop], axis=0)
            total = cumulative[-1]
            nonempty = total > 0
            rank = np.maximum(total - 1, 0) * q
            lower, upper = np.floor(rank), np.ceil(rank)
            left = np.minimum((cumulative <= lower).sum(axis=0), len(val) - 1)
            right = np.minimum((cumulative <= upper).sum(axis=0), len(val) - 1)
            z = val[left] + (val[right] - val[left]) * (rank - lower)
            z[~nonempty] = np.nan
            result[start:stop] = z
        return result
