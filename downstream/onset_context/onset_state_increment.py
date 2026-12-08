"""Prognostic information that the onset state adds to a bedside model.

Two-stage model fitted on the discovery set only.

    bedside model   two-question rule group, age, SOFA score at onset, vasopressor use, invasive ventilation
    state score     out-of-fold prediction of an L2-regularised logistic regression on h(T0-)
                    (regularisation strength chosen by stratified five-fold cross-validation)
    combined model  bedside model + state score

On the test set the AUROC of the bedside model, the onset state alone and the
combined model are compared for each outcome; paired bootstrap tests are
Holm-adjusted across the outcomes.

Usage
    python -m downstream.onset_context.onset_state_increment \\
        --design onset_design.parquet --states onset_states.npz \\
        --outcomes in_hospital_death_28d persistent_organ_support death_any_cause_28d --output tables/

``onset_design.parquet`` holds one row per case: stay_id, subject_id, set
("discovery" or "test"), rule_group (0 Late ICU onset, 1 Early onset, non-CVICU,
2 Early onset, CVICU; from the two-question rule), age, sofa_onset, vasopressor,
invasive_ventilation and the binary outcomes. ``onset_states.npz`` holds h
[n, 256] and stay_id, as written by ``sepsisflow.inference.patient_state`` for the
last scoring hour before onset.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sepsisflow.models.onset_context import load_state_scaler

from ..statistics.bootstrap import bootstrap_multiplicities, percentile_interval
from ..statistics.discrimination_metrics import bootstrap_auroc
from ..statistics.hypothesis_tests import holm_adjust, paired_bootstrap_p
from ..statistics.logistic_probe import choose_regularisation, logistic_pipeline

BASE_TERMS = ["rule_other", "rule_cvicu", "age_z", "sofa_onset_z", "vasopressor", "invasive_ventilation"]


def state_increment(design: pd.DataFrame, states: pd.DataFrame, outcomes, weights: np.ndarray, subjects: np.ndarray):
    """Returns (model table, paired-difference table).

    ``states`` is the standardised onset state indexed by stay_id; ``weights``
    the patient multiplicity matrix of the test cohort with rows following the
    sorted ``subjects``.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    d = design.loc[design.stay_id.isin(states.index) & design.rule_group.isin([0, 1, 2]) & design.age.notna()].copy()
    d["rule_other"] = d.rule_group.eq(1).astype(float)
    d["rule_cvicu"] = d.rule_group.eq(2).astype(float)
    D, T = d.loc[d.set.eq("discovery")].copy(), d.loc[d.set.eq("test")].copy()
    for c in ("age", "sofa_onset"):
        mu, sd = D[c].mean(), D[c].std(ddof=1)
        for x in (D, T):
            x[f"{c}_z"] = (x[c] - mu) / sd
    rows, deltas = [], []
    for outcome in outcomes:
        Dk, Tk = D.loc[D[outcome].notna()].copy(), T.loc[T[outcome].notna()].copy()
        yD, yT = Dk[outcome].astype(int).to_numpy(), Tk[outcome].astype(int).to_numpy()
        XD, XT = states.loc[Dk.stay_id].to_numpy(), states.loc[Tk.stay_id].to_numpy()
        C, cv_scores, folds = choose_regularisation(XD, yD)
        oof = np.full(len(yD), np.nan)
        for tr, va in folds:
            oof[va] = logistic_pipeline(C).fit(XD[tr], yD[tr]).decision_function(XD[va])
        test_score = logistic_pipeline(C).fit(XD, yD).decision_function(XT)
        mean, sd = oof.mean(), oof.std(ddof=1)
        Dk["state_score"] = (oof - mean) / sd
        Tk["state_score"] = (test_score - mean) / sd
        models = {"bedside": BASE_TERMS, "bedside_plus_state": BASE_TERMS + ["state_score"],
                  "state_only": ["state_score"]}
        position = np.searchsorted(subjects, Tk.subject_id.to_numpy())
        if not np.array_equal(subjects[position], Tk.subject_id.to_numpy()):
            raise ValueError("A test patient is outside the bootstrap population")
        w = weights[position]
        reps, lp = {}, {}
        for name, cols in models.items():
            m = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000, tol=1e-10)
            m.fit(Dk[cols].to_numpy(float), yD)
            beta = np.r_[m.intercept_, m.coef_.ravel()]
            lp[name] = np.column_stack([np.ones(len(Tk)), Tk[cols].to_numpy(float)]) @ beta
            reps[name] = bootstrap_auroc(lp[name], yT, w)
            ci = percentile_interval(reps[name])
            rows.append({"outcome": outcome, "model": name, "auroc": roc_auc_score(yT, lp[name]),
                         "ci_lower": ci["ci_lower"],
                         "ci_upper": ci["ci_upper"], "n_test": len(yT), "events_test": int(yT.sum()),
                         "n_discovery": len(yD), "events_discovery": int(yD.sum()), "C": C})
        db = reps["bedside_plus_state"] - reps["bedside"]
        good = db[np.isfinite(db)]
        deltas.append({"outcome": outcome, "contrast": "bedside_plus_state - bedside",
                       "difference": roc_auc_score(yT, lp["bedside_plus_state"]) - roc_auc_score(yT, lp["bedside"]),
                       "ci_lower": float(np.percentile(good, 2.5)), "ci_upper": float(np.percentile(good, 97.5)),
                       "p_bootstrap": paired_bootstrap_p(db), "n_test": len(yT), "events_test": int(yT.sum())})
    deltas = pd.DataFrame(deltas)
    deltas["p_holm"] = holm_adjust(deltas.p_bootstrap.to_numpy())
    return pd.DataFrame(rows), deltas


def main() -> None:
    parser = argparse.ArgumentParser(description="Onset state beyond a bedside model")
    parser.add_argument("--design", required=True)
    parser.add_argument("--states", required=True, help=".npz with h [n, 256] and stay_id")
    parser.add_argument("--outcomes", nargs="+", required=True)
    parser.add_argument("--bootstrap-subjects", default=None,
                        help="parquet with the subject_id of every patient of the test cohort "
                             "(default: test cases of the design)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    design = pd.read_parquet(args.design)
    with np.load(args.states) as z:
        h, stay_id = z["h"].astype(np.float64), z["stay_id"]
    mean, scale = load_state_scaler()
    states = pd.DataFrame((h - mean) / scale, index=stay_id)
    if args.bootstrap_subjects:
        subjects = np.sort(pd.read_parquet(args.bootstrap_subjects).subject_id.unique())
    else:
        subjects = np.sort(design.loc[design.set.eq("test"), "subject_id"].unique())
    weights = bootstrap_multiplicities(len(subjects))
    models, deltas = state_increment(design, states, args.outcomes, weights, subjects)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    models.to_csv(output / "onset_state_models.csv", index=False)
    deltas.to_csv(output / "onset_state_increment.csv", index=False)
    print(deltas.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
