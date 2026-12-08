"""Anticipation of the early course from the patient state.

For each 6-h window from 24 h before to 72 h after onset, an L2-regularised
logistic regression separates Persistent organ support from the other two
courses, using the mean patient state of each patient in the window. Models are
fitted on the discovery set (regularisation by stratified five-fold
cross-validation) and evaluated once on the test set. A bedside baseline with the
same learner (current organ support, the six SOFA components, the onset context
and ICU time) is evaluated on the same patients, and the difference is paired on
the same bootstrap replicates.

Usage
    python -m downstream.early_course.course_anticipation \\
        --discovery-states disc_states.npz --test-states test_states.npz \\
        --discovery-courses disc_courses.parquet --test-courses test_courses.parquet \\
        [--discovery-bedside disc_bedside.parquet --test-bedside test_bedside.parquet] --output tables/

State files hold h [n, 256], stay_id [n] and hours_from_onset [n] (negative
before onset); course files stay_id and course (0, 1, 2); bedside files stay_id,
hours_from_onset and one column per bedside feature.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..statistics.bootstrap import bootstrap_multiplicities
from ..statistics.discrimination_metrics import bootstrap_auroc
from ..statistics.hypothesis_tests import holm_adjust, paired_bootstrap_p
from ..statistics.logistic_probe import choose_regularisation, logistic_pipeline
from .windows import EDGES, N_WINDOWS, window_label, window_of

FIRST_WINDOW = 4                     # [-24, -18)
PERSISTENT_ORGAN_SUPPORT = 2


def window_means(stay_id: np.ndarray, hours_from_onset: np.ndarray, X: np.ndarray, courses: pd.Series) -> dict:
    """{window: (stays, mean features per patient, target)} for the patients with a course."""
    stay_id = np.asarray(stay_id)
    keep = np.isin(stay_id, courses.index.to_numpy())
    stay_id, window, X = stay_id[keep], window_of(np.asarray(hours_from_onset)[keep]), np.asarray(X)[keep]
    out = {}
    for k in range(FIRST_WINDOW, N_WINDOWS):
        sel = np.flatnonzero(window == k)
        if not len(sel):
            continue
        codes, stays = pd.factorize(stay_id[sel], sort=True)
        means = np.zeros((len(stays), X.shape[1]))
        np.add.at(means, codes, X[sel].astype(np.float64))
        means /= np.bincount(codes)[:, None]
        y = (courses.reindex(stays).to_numpy() == PERSISTENT_ORGAN_SUPPORT).astype(int)
        out[k] = (np.asarray(stays), means, y)
    return out


def fit_and_predict(discovery: dict, test: dict) -> dict:
    """{window: (test stays, predicted probability, target, C)}; fitted on discovery, applied to test."""
    out = {}
    for k in range(FIRST_WINDOW, N_WINDOWS):
        if k not in discovery or k not in test:
            continue
        _, X, y = discovery[k]
        C, _, _ = choose_regularisation(X, y)
        model = logistic_pipeline(C).fit(X, y)
        stays, Xt, yt = test[k]
        out[k] = (stays, model.predict_proba(Xt)[:, 1], yt, C)
    return out


def anticipation_table(state: dict, bedside: dict | None = None) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    rows = []
    for k, (stays, p, y, C) in state.items():
        weights = bootstrap_multiplicities(len(y))      # shared by the state and the bedside model
        bs = bootstrap_auroc(p, y, weights)
        good = bs[np.isfinite(bs)]
        row = {"window": window_label(k), "hours_from_onset_mid": float(EDGES[k] + 3),
               "phase": "pre-onset" if k < 8 else "post-onset", "n": len(y), "n_persistent_organ_support": int(y.sum()),
               "auroc_state": float(roc_auc_score(y, p)), "state_ci_lower": float(np.percentile(good, 2.5)),
               "state_ci_upper": float(np.percentile(good, 97.5)), "C_state": C}
        if bedside is not None and k in bedside:
            stays_b, pb, yb, Cb = bedside[k]
            if not (np.array_equal(stays, stays_b) and np.array_equal(y, yb)):
                raise ValueError(f"State and bedside models cover different patients in window {window_label(k)}")
            bb = bootstrap_auroc(pb, yb, weights)
            ok = np.isfinite(bs) & np.isfinite(bb)
            db = bs[ok] - bb[ok]
            row.update({"auroc_bedside": float(roc_auc_score(yb, pb)),
                        "bedside_ci_lower": float(np.percentile(bb[ok], 2.5)),
                        "bedside_ci_upper": float(np.percentile(bb[ok], 97.5)), "C_bedside": Cb,
                        "difference": float(roc_auc_score(y, p) - roc_auc_score(yb, pb)),
                        "difference_ci_lower": float(np.percentile(db, 2.5)),
                        "difference_ci_upper": float(np.percentile(db, 97.5)),
                        "p_bootstrap": paired_bootstrap_p(db)})
        rows.append(row)
    table = pd.DataFrame(rows)
    if "p_bootstrap" in table.columns:       # Holm within the pre-onset windows and within the post-onset windows
        table["p_holm"] = np.nan
        for phase in ("pre-onset", "post-onset"):
            m = table.phase.eq(phase) & table.p_bootstrap.notna()
            if m.any():
                table.loc[m, "p_holm"] = holm_adjust(table.loc[m, "p_bootstrap"].to_numpy())
    return table


def _load_states(path):
    with np.load(path) as z:
        return z["stay_id"], z["hours_from_onset"], z["h"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Early course anticipated from the patient state")
    parser.add_argument("--discovery-states", required=True)
    parser.add_argument("--test-states", required=True)
    parser.add_argument("--discovery-courses", required=True)
    parser.add_argument("--test-courses", required=True)
    parser.add_argument("--discovery-bedside", default=None)
    parser.add_argument("--test-bedside", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    courses = {s: pd.read_parquet(p).set_index("stay_id").course for s, p in
               (("discovery", args.discovery_courses), ("test", args.test_courses))}
    state = fit_and_predict(window_means(*_load_states(args.discovery_states), courses["discovery"]),
                            window_means(*_load_states(args.test_states), courses["test"]))
    bedside = None
    if args.discovery_bedside and args.test_bedside:
        frames = {}
        for s, p in (("discovery", args.discovery_bedside), ("test", args.test_bedside)):
            b = pd.read_parquet(p)
            features = [c for c in b.columns if c not in ("stay_id", "hours_from_onset")]
            frames[s] = window_means(b.stay_id.to_numpy(), b.hours_from_onset.to_numpy(),
                                     b[features].to_numpy(float), courses[s])
        bedside = fit_and_predict(frames["discovery"], frames["test"])
    table = anticipation_table(state, bedside)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "course_anticipation_by_window.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
