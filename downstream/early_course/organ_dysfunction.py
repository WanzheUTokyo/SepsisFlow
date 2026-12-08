"""New organ dysfunction within 24 h predicted from the patient state.

Scoring points are the hourly scores 0-72 h after onset. For each organ whose
current SOFA component is below 2, the model predicts whether that component
reaches 2 or more within the following 24 h. Each model is an L2-regularised
logistic regression on the patient state and hours since onset, fitted on the
development set with the regularisation strength chosen on the validation set,
and is compared on the test set with the same learner on the six current SOFA
components. Differences are paired on a patient bootstrap and Holm-adjusted
across the six organs.

Usage
    python -m downstream.early_course.organ_dysfunction \\
        --development dev_states.npz dev_sofa.parquet --validation val_states.npz val_sofa.parquet \\
        --test test_states.npz test_sofa.parquet --output tables/

A state file holds h [n, 256], stay_id and hours_from_onset; the SOFA table has
one row per state row, in the same order, with
    cur_<organ>   current 24-h SOFA component (NaN before the first SOFA row of the stay)
    fut_<organ>   highest component over the SOFA rows of the following 24 h
    n_future      number of SOFA rows in the following 24 h
for the organs respiration, coagulation, liver, cardiovascular, cns and renal.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..statistics.bootstrap import bootstrap_multiplicities
from ..statistics.discrimination_metrics import bootstrap_auroc
from ..statistics.hypothesis_tests import holm_adjust, paired_bootstrap_p
from ..statistics.logistic_probe import C_GRID, logistic_pipeline

ORGANS = ["respiration", "coagulation", "liver", "cardiovascular", "cns", "renal"]


def add_labels(sofa: pd.DataFrame) -> pd.DataFrame:
    """new_<organ>: among rows whose current component is below 2 and that have a SOFA row in
    the following 24 h, whether the component reaches 2 or more (NaN where undefined)."""
    lab = sofa.copy()
    lab["n_future"] = lab.n_future.fillna(0).astype(int)
    lab["has_current"] = lab.cur_respiration.notna()
    for o in ORGANS:
        c = lab[f"cur_{o}"]
        defined = c.notna() & (c < 2) & (lab.n_future > 0)
        lab[f"new_{o}"] = np.where(defined, (lab[f"fut_{o}"] >= 2).astype(float), np.nan)
    return lab


def design(lab: pd.DataFrame, h: np.ndarray, kind: str) -> np.ndarray:
    tau = lab.hours_from_onset.to_numpy(np.float64)[:, None]
    if kind == "state":
        return np.hstack([h.astype(np.float64), tau])
    return np.hstack([lab[[f"cur_{o}" for o in ORGANS]].to_numpy(np.float64), tau])


def fit(dev_lab, dev_h, val_lab, val_h, n_jobs: int = 1) -> tuple[dict, dict]:
    """{configuration: model} and the chosen C, for the state and the SOFA readout of each organ.

    Every C of the grid is fitted on the development set; the C with the highest
    validation AUROC is kept (ties: smaller C).
    """
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score

    def run(kind, organ, C):
        label = f"new_{organ}"
        mtr = dev_lab[label].notna().to_numpy() & dev_lab.has_current.to_numpy()
        mva = val_lab[label].notna().to_numpy() & val_lab.has_current.to_numpy()
        ytr, yva = dev_lab.loc[mtr, label].to_numpy().astype(int), val_lab.loc[mva, label].to_numpy().astype(int)
        model = logistic_pipeline(C).fit(design(dev_lab.loc[mtr], dev_h[mtr], kind), ytr)
        auc = float(roc_auc_score(yva, model.predict_proba(design(val_lab.loc[mva], val_h[mva], kind))[:, 1]))
        return kind, organ, C, auc, model, int(mtr.sum()), int(ytr.sum())

    jobs = [(kind, o, C) for o in ORGANS for kind in ("state", "sofa") for C in C_GRID]
    results = Parallel(n_jobs=n_jobs, backend="threading")(delayed(run)(*j) for j in jobs)
    models, choices = {}, {}
    for o in ORGANS:
        for kind in ("state", "sofa"):
            rr = sorted((r for r in results if r[0] == kind and r[1] == o), key=lambda r: r[2])
            aucs = [r[3] for r in rr]
            best = int(np.argmax(np.round(aucs, 12)))
            models[(kind, o)] = rr[best][4]
            choices[(kind, o)] = {"C": rr[best][2], "validation_auroc": aucs[best], "n_development": rr[best][5],
                                  "events_development": rr[best][6]}
    return models, choices


def evaluate(models: dict, choices: dict, test_lab: pd.DataFrame, test_h: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    patients = np.sort(test_lab.stay_id.unique())
    pidx = pd.Series(np.arange(len(patients)), index=patients).loc[test_lab.stay_id].to_numpy()
    multiplicity = bootstrap_multiplicities(len(patients))
    has_current = test_lab.has_current.to_numpy()
    rows = []
    for o in ORGANS:
        label = f"new_{o}"
        m = test_lab[label].notna().to_numpy() & has_current
        y = test_lab.loc[m, label].to_numpy().astype(float)
        row_weights = multiplicity[pidx[m]]
        res, boots = {}, {}
        for kind in ("state", "sofa"):
            p_all = np.full(len(test_lab), np.nan)
            x_current = design(test_lab.loc[has_current], test_h[has_current], kind)
            p_all[has_current] = models[(kind, o)].predict_proba(x_current)[:, 1]
            s = p_all[m]
            boots[kind] = bootstrap_auroc(s, y, row_weights)
            good = boots[kind][np.isfinite(boots[kind])]
            res[kind] = (float(roc_auc_score(y, s)), float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5)))
        db = boots["state"] - boots["sofa"]
        db = db[np.isfinite(db)]
        p = paired_bootstrap_p(db)
        rows.append({"organ": o,
                     "auroc_state": res["state"][0],
                     "state_ci_lower": res["state"][1], "state_ci_upper": res["state"][2],
                     "auroc_sofa": res["sofa"][0],
                     "sofa_ci_lower": res["sofa"][1], "sofa_ci_upper": res["sofa"][2],
                     "difference": res["state"][0] - res["sofa"][0],
                     "difference_ci_lower": float(np.percentile(db, 2.5)),
                     "difference_ci_upper": float(np.percentile(db, 97.5)), "p_bootstrap": p, "n_rows": int(m.sum()),
                     "n_events": int(y.sum()), "n_patients": int(test_lab.loc[m, "stay_id"].nunique()),
                     "C_state": choices[("state", o)]["C"], "C_sofa": choices[("sofa", o)]["C"]})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_adjust(table.p_bootstrap.to_numpy())
    return table


def _load(states_path, sofa_path):
    with np.load(states_path) as z:
        h, stay_id, tau = z["h"], z["stay_id"], z["hours_from_onset"]
    sofa = pd.read_parquet(sofa_path).reset_index(drop=True)
    if len(sofa) != len(h):
        raise ValueError("The SOFA table must have one row per state row, in the same order")
    sofa["stay_id"], sofa["hours_from_onset"] = stay_id, tau
    keep = ((tau >= 0) & (tau <= 72))
    return add_labels(sofa.loc[keep].reset_index(drop=True)), h[keep]


def main() -> None:
    parser = argparse.ArgumentParser(description="New organ dysfunction within 24 h from the patient state")
    parser.add_argument("--development", nargs=2, required=True, metavar=("STATES", "SOFA"))
    parser.add_argument("--validation", nargs=2, required=True, metavar=("STATES", "SOFA"))
    parser.add_argument("--test", nargs=2, required=True, metavar=("STATES", "SOFA"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    dev_lab, dev_h = _load(*args.development)
    val_lab, val_h = _load(*args.validation)
    test_lab, test_h = _load(*args.test)
    models, choices = fit(dev_lab, dev_h, val_lab, val_h, args.jobs)
    table = evaluate(models, choices, test_lab, test_h)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "organ_dysfunction_auroc.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
