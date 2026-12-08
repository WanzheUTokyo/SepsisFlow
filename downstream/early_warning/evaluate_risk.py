"""Evaluate hourly risk predictions: discrimination, alarms, calibration and net benefit.

Thresholds, calibrators and burden matching are fixed on a development cohort
(the alarm-development subset of the validation set in the study) and replayed
on the evaluation cohort.

Usage
    python -m downstream.early_warning.evaluate_risk \\
        --development dev_frame.parquet --evaluation test_frame.parquet \\
        --predictions SepsisFlow=sepsisflow_risk.parquet [OtherModel=other.parquet ...] \\
        --reference SepsisFlow --output tables/

Frames follow ``cohort.py``; a prediction file holds stay_id, pred_index and
risk_24h (optionally risk_6h, risk_12h) for the scoring hours of both frames.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from sepsisflow.models.risk_branch import platt_apply

from .alarms import alarm_summary, select_threshold
from .burden_matching import BEDSIDE_RULES, same_burden
from .calibration import calibration, platt_fit
from .cohort import HORIZONS, Cohort
from .decision_curve import decision_curve
from .discrimination import discrimination

TARGET_BURDEN = 0.30931459822430435     # first alarms per patient-day on the alarm-development subset


def load_predictions(specs, development: Cohort, evaluation: Cohort):
    models = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        table = pd.read_parquet(path)
        horizons = [h for h in HORIZONS if f"risk_{h}h" in table.columns]
        cols = [f"risk_{h}h" for h in horizons]
        dev, test = development.align(table, cols), evaluation.align(table, cols)
        models[name] = {"development": {h: dev[f"risk_{h}h"] for h in horizons},
                        "evaluation": {h: test[f"risk_{h}h"] for h in horizons}}
    return models


def evaluate(development: Cohort, evaluation: Cohort, models: dict, reference: str | None = None,
             target_burden: float = TARGET_BURDEN) -> dict[str, pd.DataFrame]:
    out = {}
    probs = {name: m["evaluation"] for name, m in models.items()}
    out["discrimination"], out["discrimination_paired"] = discrimination(evaluation, probs, HORIZONS, reference)

    # alarms at the threshold fixed on the development cohort
    thresholds, alarms = [], []
    for name, m in models.items():
        thr, info = select_threshold(development.frame, m["development"][24], target_burden, development.stays)
        thresholds.append({"model": name, "threshold": thr, **info})
        alarms.append(alarm_summary(evaluation, m["evaluation"][24], thr, name))
    out["alarm_thresholds"], out["alarms"] = pd.DataFrame(thresholds), pd.concat(alarms, ignore_index=True)

    # detection at the burden of each bedside rule
    rules = [r for r, (score, _) in BEDSIDE_RULES.items()
             if score in development.frame.columns and score in evaluation.frame.columns]
    if rules:
        models24 = {n: {"development": m["development"][24], "evaluation": m["evaluation"][24]}
                    for n, m in models.items()}
        out["same_burden"], out["same_burden_vs_rule"] = same_burden(development, evaluation, models24, rules)

    # Platt scaling on the development cohort -> calibration and decision curves
    platt, calibrated = [], {}
    for name, m in models.items():
        calibrated[name] = {}
        for h, p in m["development"].items():
            intercept, slope = platt_fit(p, development.labels(h))
            platt.append({"model": name, "horizon_hours": h, "intercept": intercept, "slope": slope})
            calibrated[name][h] = platt_apply(m["evaluation"][h], intercept, slope)
    out["platt"] = pd.DataFrame(platt)
    out["calibration"] = calibration(evaluation, calibrated, HORIZONS)
    out["decision_curve"], out["decision_curve_intervals"] = decision_curve(evaluation, calibrated, (24,), reference)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate hourly sepsis-risk predictions")
    parser.add_argument("--development", required=True, help="scoring frame of the development cohort (parquet)")
    parser.add_argument("--evaluation", required=True, help="scoring frame of the evaluation cohort (parquet)")
    parser.add_argument("--predictions", nargs="+", required=True, help="NAME=prediction.parquet")
    parser.add_argument("--reference", default=None, help="model against which paired differences are taken")
    parser.add_argument("--target-burden", type=float, default=TARGET_BURDEN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--output", required=True, help="output directory for the tables")
    args = parser.parse_args()

    development = Cohort.from_frame(pd.read_parquet(args.development), args.seed, args.repeats)
    evaluation = Cohort.from_frame(pd.read_parquet(args.evaluation), args.seed, args.repeats)
    models = load_predictions(args.predictions, development, evaluation)
    tables = evaluate(development, evaluation, models, args.reference, args.target_burden)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.17g")
    print(tables["discrimination"].loc[tables["discrimination"].horizon_hours.eq(24)]
          .pivot_table(index="model", columns="metric", values="estimate").to_string())


if __name__ == "__main__":
    main()
