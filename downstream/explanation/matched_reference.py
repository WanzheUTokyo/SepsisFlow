"""Interventional TreeSHAP against a reference matched on the ICU hour.

Every explained scoring hour is compared with development-set scores at the
same whole hour since ICU admission, so attributions sum to the output of the
score minus the mean output of patients at the same ICU hour, and the ICU-time
inputs receive no attribution by construction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sepsisflow.inference.inputs import ScoringInputs
from sepsisflow.models.risk_branch import RiskBranch, assemble_inputs

from ..statistics.bootstrap import SEED

N_REFERENCE_ROWS = 50


def reference_rows(reference_hours: np.ndarray, hours, n_ref: int = N_REFERENCE_ROWS) -> dict:
    """Reference rows of every needed whole ICU hour.

    Candidates are the development-set rows at that hour; the window is widened
    by one hour at a time while there are fewer than 20 candidates; if there are
    more than ``n_ref``, ``n_ref`` are drawn without replacement (one fixed draw
    per hour, shared by every explained row of that hour).
    """
    rows = np.arange(len(reference_hours))
    order = np.argsort(reference_hours, kind="stable")
    hs, rs = reference_hours[order], rows[order]
    out = {}
    for h in sorted(set(int(x) for x in hours)):
        w = 0
        while True:
            lo, hi = np.searchsorted(hs, h - w, "left"), np.searchsorted(hs, h + w, "right")
            cand = np.sort(rs[lo:hi])
            if len(cand) >= 20 or w > 10_000:
                break
            w += 1
        if len(cand) > n_ref:
            cand = np.sort(np.random.default_rng(SEED).choice(cand, size=n_ref, replace=False))
        out[h] = cand
    return out


def model_inputs(model: RiskBranch, inputs: ScoringInputs, embeddings: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The 1,710 model inputs of the selected scoring rows."""
    rows = np.asarray(rows, np.int64)
    components = model.event_components(np.asarray(embeddings[rows]))
    return assemble_inputs(np.asarray(inputs.features[rows]), inputs.icu_time[rows], components)


_WORKER = {}


def _init_worker(model_file: str) -> None:
    import lightgbm as lgb
    import shap

    _WORKER["booster"] = lgb.Booster(model_file=model_file)
    _WORKER["shap"] = shap


def _explain(task):
    """Explain the rows of one whole ICU hour against the reference rows of that hour."""
    task_id, X, R = task
    booster, shap = _WORKER["booster"], _WORKER["shap"]
    X = np.ascontiguousarray(X, dtype=np.float64)
    R = np.ascontiguousarray(R, dtype=np.float64)
    explainer = shap.TreeExplainer(booster, data=R, feature_perturbation="interventional", model_output="raw")
    phi = np.asarray(explainer.shap_values(X, check_additivity=False), dtype=np.float64)
    fx = booster.predict(X, raw_score=True).astype(np.float64)
    base = float(booster.predict(R, raw_score=True).astype(np.float64).mean())
    return task_id, phi, fx, base


def attribute(model_file: str, X: np.ndarray, hours: np.ndarray, reference: dict[int, np.ndarray],
              chunk: int = 256, processes: int = 1):
    """Interventional TreeSHAP of every row of ``X`` against the reference rows of its ICU hour.

    Returns (phi [n, n_inputs], f(x) [n], mean reference output [n]) on the log-odds scale.
    """
    tasks = []
    for h in pd.Series(hours).value_counts().index.tolist():        # largest hour first
        ix = np.flatnonzero(hours == h)
        for s in range(0, len(ix), chunk):
            tasks.append((int(h), ix[s:s + chunk]))
    n = len(X)
    phi = np.zeros(X.shape, dtype=np.float64)
    fx, base = np.full(n, np.nan), np.full(n, np.nan)

    def collect(result):
        task_id, p, f, b = result
        ix = tasks[task_id][1]
        phi[ix], fx[ix], base[ix] = p, f, b

    generator = ((tid, X[ix], reference[h]) for tid, (h, ix) in enumerate(tasks))
    if processes > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(processes, initializer=_init_worker, initargs=(model_file,)) as pool:
            for result in pool.imap_unordered(_explain, generator, chunksize=1):
                collect(result)
    else:
        _init_worker(model_file)
        for task in generator:
            collect(_explain(task))
    return phi, fx, base
