"""Alarm replay: first alarm of each stay, alarm burden and lead time.

Each stay raises at most one alarm, at the first scoring hour whose risk reaches
the threshold. The crossing is found without looking at the outcome and is
classified afterwards. The alarm burden is the number of first alarms per 24
patient-hours at risk.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..statistics.bootstrap import percentile_interval
from .cohort import Cohort, stay_table


def replay_alarms(frame: pd.DataFrame, risk: np.ndarray, threshold: float, stays: Optional[pd.DataFrame] = None,
                  first_score_only: bool = False) -> pd.DataFrame:
    """Stay-level alarm ledger: first scoring hour whose risk reaches the threshold.

    The crossing is found without looking at the outcome and classified
    afterwards: ``valid`` when the alarm of a case falls 0-24 h before onset,
    ``early`` when it falls more than 24 h before onset. ``risk`` is aligned
    with the rows of ``frame``.
    """
    f = frame[["stay_id", "pred_time", "time_to_event"]].copy()
    f["_risk"] = np.asarray(risk, dtype=np.float64)
    if not (np.isfinite(f._risk).all() and f._risk.between(0, 1).all()):
        raise ValueError("Invalid probability")
    f = f.sort_values(["stay_id", "pred_time"])
    t = (stay_table(frame) if stays is None else stays).copy().set_index("stay_id")
    lookup = f.groupby("stay_id", sort=False).head(1) if first_score_only else f
    a = lookup.loc[lookup._risk.to_numpy(np.float64) >= float(threshold)]
    a = a.groupby("stay_id", sort=False).head(1).set_index("stay_id")
    t["alarm_time"] = a.pred_time.reindex(t.index)
    t["alarm_risk"] = a._risk.reindex(t.index)
    t["alarmed"] = t.alarm_time.notna()
    t["lead_hours"] = a.time_to_event.reindex(t.index)
    t["valid"] = t["case"] & t.alarmed & t.lead_hours.gt(0) & t.lead_hours.le(24)
    t["early"] = t["case"] & t.alarmed & t.lead_hours.gt(24)
    t["noncase_alarm"] = ~t["case"] & t.alarmed
    t["at_first"] = t.alarmed & t.alarm_time.eq(t.first_time)
    t["threshold"] = float(threshold)
    return t.reset_index()


def select_threshold(frame: pd.DataFrame, risk: np.ndarray, target_burden: float,
                     stays: Optional[pd.DataFrame] = None) -> tuple[float, dict]:
    """Threshold whose alarm burden (first alarms per patient-day) is closest to,
    without exceeding, the target; the highest threshold on ties."""
    risk = np.asarray(risk, dtype=np.float64)
    if len(risk) == 0 or not np.isfinite(risk).all() or not ((risk >= 0) & (risk <= 1)).all():
        raise ValueError("Threshold development requires non-empty finite probabilities")
    base = stay_table(frame) if stays is None else stays
    exposure = float(base.exposure.sum())
    candidates = np.r_[np.unique(risk), np.nextafter(float(risk.max()), np.inf)]
    maxima = np.sort(pd.Series(risk).groupby(frame.stay_id.to_numpy()).max().to_numpy(np.float64))
    counts = len(maxima) - np.searchsorted(maxima, candidates, side="left")
    burdens = counts * 24 / exposure
    eligible = burdens <= target_burden + 1e-12
    best = int(counts[eligible].max())
    threshold = float(candidates[eligible & (counts == best)].max())
    return threshold, {"target_burden": float(target_burden), "actual_burden": float(best * 24 / exposure),
                       "alarms": best, "exposure_hours": exposure}


def alarm_metrics(cohort: Cohort, ledger: pd.DataFrame) -> dict:
    """{metric: (estimate, replicates, numerator, denominator)} of a stay-level alarm ledger.

        case_detection        detected cases / cases
        ppv                   detected cases / first alarms
        burden                first alarms per 24 patient-hours at risk
        alarms_per_100_stays
    """
    one = np.ones(len(ledger))
    spec = {"case_detection": (ledger.valid, ledger["case"], 1), "ppv": (ledger.valid, ledger.alarmed, 1),
            "burden": (ledger.alarmed, ledger.exposure, 24), "alarms_per_100_stays": (ledger.alarmed, one, 100)}
    out = {}
    for k, (num, den, scale) in spec.items():
        n, d = float(np.asarray(num, float).sum()), float(np.asarray(den, float).sum())
        out[k] = (n * scale / d if d > 0 else np.nan, cohort.boot.ratio(ledger, num, den, scale), n, d)
    return out


def alarm_summary(cohort: Cohort, risk: np.ndarray, threshold: float, name: str = "model") -> pd.DataFrame:
    """Alarm metrics and median lead time of the first alarm at a fixed threshold."""
    ledger = replay_alarms(cohort.frame, risk, threshold, cohort.stays)
    rows = []
    for k, (est, rep, n, d) in alarm_metrics(cohort, ledger).items():
        rows.append({"model": name, "threshold": threshold, "metric": k, "estimate": est, "numerator": n,
                     "denominator": d, **percentile_interval(rep)})
    lead = ledger.lead_hours.where(ledger.valid)
    finite = np.asarray(lead, float)
    finite = finite[np.isfinite(finite)]
    q25, median, q75 = np.quantile(finite, [0.25, 0.5, 0.75], method="linear") if len(finite) else [np.nan] * 3
    rows.append({"model": name, "threshold": threshold, "metric": "lead_hours_median", "estimate": float(median),
                 "numerator": np.nan, "denominator": len(finite), "q25": float(q25), "q75": float(q75),
                 **percentile_interval(cohort.boot.quantile(ledger, lead))})
    return pd.DataFrame(rows)
