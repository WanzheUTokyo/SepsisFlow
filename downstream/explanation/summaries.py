"""Summaries of the attributions: concept ranking and within-patient change before onset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..statistics.bootstrap import REPEATS, SEED

# time to onset (hours): lower bound (exclusive), upper bound (inclusive), label
BINS = [(0, 6, "0-6 h"), (6, 12, "6-12 h"), (12, 24, "12-24 h"), (24, np.inf, ">24 h")]
BIN_ORDER = [">24 h", "12-24 h", "6-12 h", "0-6 h"]


def ranking(values: np.ndarray, names, level: str) -> pd.DataFrame:
    """Mean absolute concept attribution with a patient bootstrap (95% CI and rank interval)."""
    rng = np.random.default_rng(SEED)
    n = len(values)
    a = np.abs(values)
    bi = rng.integers(0, n, size=(REPEATS, n))
    bm = np.stack([a[b].mean(0) for b in bi])
    ranks = np.argsort(np.argsort(-bm, axis=1), axis=1) + 1
    est = a.mean(0)
    return pd.DataFrame({level: names, "n_rows": n, "mean_abs_shap": est, "ci_lower": np.quantile(bm, 0.025, axis=0),
                         "ci_upper": np.quantile(bm, 0.975, axis=0), "rank": np.argsort(np.argsort(-est)) + 1,
                         "rank_interval_lower": np.quantile(ranks, 0.025, axis=0).astype(int),
                         "rank_interval_upper": np.quantile(ranks, 0.975, axis=0).astype(int),
                         "mean_signed_shap": values.mean(0)})


def bin_label(time_to_onset) -> np.ndarray:
    out = np.full(len(time_to_onset), None, dtype=object)
    for lo, hi, label in BINS:
        out[(time_to_onset > lo) & (time_to_onset <= hi)] = label
    return out


def _bin_means(time_to_onset, values) -> dict:
    ok = time_to_onset > 0
    label, values = bin_label(time_to_onset[ok]), values[ok]
    return {b: (float(values[label == b].mean()) if (label == b).any() else np.nan) for b in BIN_ORDER}


def within_patient_change(case_frame: pd.DataFrame, control_frame: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Change of a signal from more than 24 h before onset to the last 6 h, cases against matched patients.

    ``case_frame`` / ``control_frame`` hold stay_id, hours_in_icu, the signal
    ``value`` and, for cases, time_to_event. The primary contrast is the change in
    cases minus the mean change of their matched patients, with a bootstrap by
    matched set.
    """
    controls = {s: g for s, g in control_frame.groupby("stay_id")}
    cases = {s: g for s, g in case_frame.groupby("stay_id")}
    case_bins, control_bins, control_change = [], [], []
    for c, grp in pairs.groupby("case_stay", sort=True):
        H = float(grp.index_hour.iloc[0])
        cg = cases[c]
        case_bins.append(_bin_means(cg.time_to_event.to_numpy(float), cg["value"].to_numpy(float)))
        kb = [_bin_means(H - controls[s].hours_in_icu.to_numpy(float), controls[s]["value"].to_numpy(float))
              for s in grp.control_stay]
        control_bins.append({b: np.nanmean([k[b] for k in kb]) for b in BIN_ORDER})
        control_change.append(np.nanmean([k["0-6 h"] - k[">24 h"] for k in kb]))
    cb = np.array([[s[b] for b in BIN_ORDER] for s in case_bins])
    kbm = np.array([[s[b] for b in BIN_ORDER] for s in control_bins])
    kch = np.asarray(control_change)
    cch = cb[:, 3] - cb[:, 0]
    n_sets = len(cb)
    bi = np.random.default_rng(SEED).integers(0, n_sets, size=(REPEATS, n_sets))

    def ci(x):
        bm = np.array([np.nanmean(x[b]) for b in bi])
        return float(np.nanmean(x)), float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))

    out = []
    for j, b in enumerate(BIN_ORDER):
        for group, arr in (("sepsis cases", cb), ("matched patients without sepsis", kbm)):
            est, lo, hi = ci(arr[:, j])
            out.append({"group": group, "time_to_onset": b, "n_matched_sets": n_sets, "mean_shap": est,
                        "ci_lower": lo, "ci_upper": hi})
    for name, x in (("case change (0-6 h minus >24 h)", cch), ("mean control change (0-6 h minus >24 h)", kch),
                    ("contrast: case change minus mean control change", cch - kch)):
        est, lo, hi = ci(x)
        out.append({"group": name, "time_to_onset": "0-6 h minus >24 h", "n_matched_sets": n_sets, "mean_shap": est,
                    "ci_lower": lo, "ci_upper": hi})
    return pd.DataFrame(out)
