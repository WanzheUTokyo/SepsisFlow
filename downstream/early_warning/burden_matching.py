"""Detection at the alarm burden of the bedside scores.

A bedside rule and a model are compared at the same workload. For every rule the
model threshold is chosen on the development cohort as the one whose alarm
burden is closest to, without exceeding, the burden of the rule; both are then
replayed on the evaluation cohort.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..statistics.bootstrap import percentile_interval
from .alarms import alarm_metrics, replay_alarms, select_threshold
from .cohort import Cohort

# rule -> (score column, alarm when the score reaches this value)
BEDSIDE_RULES = {
    "qsofa_ge2": ("qsofa", 2),
    "sirs_ge2": ("sirs", 2),
    "news2_ge5": ("news2", 5),
    "news2_ge7": ("news2", 7),
}


def same_burden(development: Cohort, evaluation: Cohort, models: Mapping[str, Mapping[str, np.ndarray]],
                rules: Sequence[str] = ("qsofa_ge2", "sirs_ge2", "news2_ge5")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detection at the alarm burden of each bedside rule.

    For every rule the model threshold is chosen on the development cohort as the
    one whose burden is closest to, without exceeding, the burden of the rule;
    both are then replayed on the evaluation cohort. ``models`` maps a name to
    {"development": 24-h risk, "evaluation": 24-h risk}, aligned with the frames.
    Returns (summary, model-minus-rule differences).
    """
    summary, differences = [], []
    for key in rules:
        score, cut = BEDSIDE_RULES[key]
        rule_eval = (evaluation.frame[score] >= cut).astype(float).to_numpy()
        rule_dev = (development.frame[score] >= cut).astype(float).to_numpy()
        rl = replay_alarms(evaluation.frame, rule_eval, 0.5, evaluation.stays)
        rm = alarm_metrics(evaluation, rl)
        dl = replay_alarms(development.frame, rule_dev, 0.5, development.stays)
        dev_burden = float(dl.alarmed.sum() * 24 / dl.exposure.sum())
        for k, (est, rep, n, d) in rm.items():
            summary.append({"policy": key, "family": "bedside rule", "model": key, "threshold": 0.5, "metric": k,
                            "estimate": est, "numerator": n, "denominator": d, **percentile_interval(rep),
                            "development_burden_of_rule": dev_burden})
        for name, arr in models.items():
            thr, info = select_threshold(development.frame, arr["development"], dev_burden, development.stays)
            led = replay_alarms(evaluation.frame, arr["evaluation"], thr, evaluation.stays)
            mm = alarm_metrics(evaluation, led)
            for k, (est, rep, n, d) in mm.items():
                summary.append({"policy": key, "family": "model at the burden of the rule", "model": name,
                                "threshold": thr, "metric": k, "estimate": est, "numerator": n, "denominator": d,
                                **percentile_interval(rep), "development_burden_of_rule": dev_burden,
                                "development_burden_of_model": info["actual_burden"]})
                differences.append({"policy": key, "model": name, "metric": k, "difference": est - rm[k][0],
                                    **percentile_interval(rep - rm[k][1]), "direction": "model minus rule"})
    return pd.DataFrame(summary), pd.DataFrame(differences)
