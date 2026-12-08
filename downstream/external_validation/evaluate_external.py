"""External validation with frozen parameters.

Preprocessing statistics, model weights, calibrators and the alarm threshold all
come from the development database; no parameter is fitted on the external
database. Reported here:

    discrimination     AUROC and AUPRC with a patient bootstrap and with a bootstrap that resamples whole hospitals
    alarms             replay of the frozen alarm threshold
    calibration        as transported (frozen Platt scaling) and after local logistic recalibration
                       with five-fold cross-fitting by patient

Usage
    python -m downstream.external_validation.evaluate_external \\
        --frame external_frame.parquet --predictions external_risk.parquet --output tables/

The frame follows ``downstream/early_warning/cohort.py`` and also holds hospital_id;
the prediction file is the output of ``sepsisflow.inference.risk``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sepsisflow.models.risk_branch import RiskBranch

from ..early_warning.alarms import alarm_summary
from ..early_warning.calibration import calibration
from ..early_warning.cohort import HORIZONS, Cohort
from ..early_warning.decision_curve import decision_curve
from ..early_warning.discrimination import discrimination
from ..statistics.bootstrap import REPEATS, SEED, bootstrap_multiplicities, percentile_interval
from ..statistics.discrimination_metrics import bootstrap_distributions, point_estimates, prepare_groups


def hospital_multiplicities(cohort: Cohort) -> np.ndarray:
    """[patients, repeats] multiplicities of a bootstrap that resamples whole hospitals."""
    hospital = cohort.frame.hospital_id.to_numpy()
    hospitals = np.sort(np.unique(hospital))
    by_hospital = bootstrap_multiplicities(len(hospitals), SEED, REPEATS)
    of_subject = pd.Series(hospital, index=cohort.frame.subject_id.to_numpy()).groupby(level=0).first() \
        .reindex(cohort.subjects).to_numpy()
    return by_hospital[np.searchsorted(hospitals, of_subject)].astype(np.int32)


def discrimination_by_hospital_bootstrap(cohort: Cohort, probs: dict) -> pd.DataFrame:
    weights = hospital_multiplicities(cohort)
    rows = []
    for h, p in probs.items():
        y = cohort.labels(h)
        groups = prepare_groups(p, y, cohort.patient, len(cohort.subjects))
        parts = [bootstrap_distributions(groups, weights[:, s:s + 100]) for s in range(0, REPEATS, 100)]
        point = point_estimates(p, y)
        for k in ("AUROC", "AUPRC"):
            rows.append({"horizon_hours": h, "metric": k, "estimate": point[k],
                         **percentile_interval(np.concatenate([q[k] for q in parts])),
                         "n_hospitals": int(cohort.frame.hospital_id.nunique()), "bootstrap": "whole hospitals"})
    return pd.DataFrame(rows)


def local_recalibration(cohort: Cohort, probability: np.ndarray, horizon: int):
    """Logistic recalibration on the logit of the transported risk with five-fold cross-fitting by patient.

    Returns the out-of-fold recalibrated probability and the intercept and slope of the fit on all data.
    """
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression

    y = cohort.labels(horizon).astype(int)
    pr = np.clip(np.asarray(probability, np.float64), 1e-6, 1 - 1e-6)
    x = np.log(pr / (1 - pr)).reshape(-1, 1)
    fold = (np.random.default_rng(SEED).permutation(len(cohort.subjects)) % 5)[cohort.patient]
    oof = np.empty(len(y))
    for k in range(5):
        train, test = fold != k, fold == k
        fold_model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(x[train], y[train])
        oof[test] = fold_model.decision_function(x[test])
    full = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(x, y)
    return expit(oof), float(full.intercept_[0]), float(full.coef_[0, 0])


def evaluate_external(cohort: Cohort, probs: dict, model: RiskBranch) -> dict[str, pd.DataFrame]:
    out = {}
    out["discrimination"], _ = discrimination(cohort, {"SepsisFlow": probs}, HORIZONS)
    out["discrimination_hospital_bootstrap"] = discrimination_by_hospital_bootstrap(cohort, probs)
    out["alarms"] = alarm_summary(cohort, probs[24], model.alarm_threshold, "SepsisFlow")
    transported = {h: model.calibrate(p, h) for h, p in probs.items()}
    recalibrated, parameters = {}, []
    for h, p in probs.items():
        recalibrated[h], intercept, slope = local_recalibration(cohort, p, h)
        parameters.append({"horizon_hours": h, "intercept": intercept, "slope": slope})
    out["calibration"] = pd.concat([
        calibration(cohort, {"SepsisFlow": transported}, HORIZONS).assign(scale="transported (frozen Platt scaling)"),
        calibration(cohort, {"SepsisFlow": recalibrated}, HORIZONS).assign(scale="local recalibration (cross-fitted)"),
    ], ignore_index=True)
    out["local_recalibration_parameters"] = pd.DataFrame(parameters)
    curve, intervals = decision_curve(cohort, {"transported": transported, "recalibrated": recalibrated}, (24,))
    out["decision_curve"], out["decision_curve_intervals"] = curve, intervals
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="External validation of SepsisFlow with frozen parameters")
    parser.add_argument("--frame", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--weights", default=None, help="risk-branch weight directory (default: weights/risk_branch)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cohort = Cohort.from_frame(pd.read_parquet(args.frame), SEED, REPEATS)
    aligned = cohort.align(pd.read_parquet(args.predictions), [f"risk_{h}h" for h in HORIZONS])
    probs = {h: aligned[f"risk_{h}h"] for h in HORIZONS}
    tables = evaluate_external(cohort, probs, RiskBranch.from_pretrained(args.weights))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.17g")
    shown = tables["discrimination"].loc[tables["discrimination"].metric.isin(["AUROC", "AUPRC"])]
    print(shown.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
