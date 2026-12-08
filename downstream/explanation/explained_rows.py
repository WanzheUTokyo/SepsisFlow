"""Which scoring hours are explained, and the patients each case is compared with.

Explained rows: every sepsis case at its last score before onset and one random
score of each of 2,000 random stays without sepsis. Within-patient change is
computed in the cases with scores both more than 24 h before onset and in the
last 6 h before onset, each matched to up to five patients without sepsis who
were still in the ICU at the case's onset hour.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sepsisflow.inference.inputs import ScoringInputs

from ..statistics.bootstrap import SEED

N_NONCASE_STAYS = 2000


def integer_icu_hour(hours_in_icu) -> np.ndarray:
    """Whole hour since ICU admission of a scoring row (floor, with a 1e-6 h tolerance for float noise)."""
    return np.floor(np.asarray(hours_in_icu, dtype=np.float64) + 1e-6).astype(np.int64)


def load_frame(directory: str | Path) -> tuple[ScoringInputs, pd.DataFrame]:
    inputs = ScoringInputs.load(directory)
    frame = pd.read_parquet(Path(directory) / "index.parquet")
    frame["row"] = np.arange(len(frame))
    frame["icu_hour"] = integer_icu_hour(frame.hours_in_icu.to_numpy())
    return inputs, frame


def explained_rows(v: pd.DataFrame):
    """Cases at the last score before onset plus one random score of each of 2,000 random stays without sepsis.

    Returns (explained rows, all pre-onset scores of the cases, case stays).
    """
    case_stays = np.sort(v.stay_id[v.event_type == 1].unique())
    case_scores = v[v.stay_id.isin(case_stays) & (v.event_type == 1) & (v.time_to_event > 0)]
    last = case_scores.sort_values(["stay_id", "time_to_event"]).groupby("stay_id", as_index=False).head(1)
    rng = np.random.default_rng(SEED)
    non = v[v.event_type.isin([0, 2]) & ~v.stay_id.isin(case_stays)]
    stays = np.sort(non.stay_id.unique())
    pick = rng.choice(stays, size=min(N_NONCASE_STAYS, len(stays)), replace=False)
    ns = non[non.stay_id.isin(pick)].sort_values(["stay_id", "pred_index"])
    ns = ns.groupby("stay_id", group_keys=False).apply(lambda d: d.iloc[[int(rng.integers(len(d)))]])
    rows = pd.concat([last.assign(kind="sepsis case, last score before onset"),
                      ns.assign(kind="no sepsis, random score")], ignore_index=True)
    rows = rows.iloc[np.argsort(rows.row.to_numpy())].reset_index(drop=True)
    return rows, case_scores.sort_values("row").reset_index(drop=True), case_stays


def cases_with_early_and_late_scores(case_scores: pd.DataFrame) -> np.ndarray:
    """Cases with at least one score more than 24 h before onset and one in the last 6 h."""
    tte = case_scores.time_to_event.to_numpy(float)
    g = pd.DataFrame({"stay_id": case_scores.stay_id.to_numpy(), "early": tte > 24,
                      "late": (tte > 0) & (tte <= 6)}).groupby("stay_id")
    f = g[["early", "late"]].any()
    return np.sort(f.index[f.early & f.late].to_numpy())


def onset_hour(case_scores: pd.DataFrame) -> pd.Series:
    """Onset time in hours since ICU admission of each case."""
    o = case_scores.hours_in_icu.to_numpy(float) + case_scores.time_to_event.to_numpy(float)
    return pd.DataFrame({"stay_id": case_scores.stay_id.to_numpy(), "o": o}).groupby("stay_id").o.min()


def matched_controls(v: pd.DataFrame, case_scores: pd.DataFrame, cases: np.ndarray):
    """Up to five patients without sepsis per case.

    Eligible: a stay without sepsis that was still in the ICU at the onset hour H
    of the case, with a score more than 24 h before H and one within 6 h before H.
    """
    oh = onset_hour(case_scores)
    non = v[v.event_type.isin([0, 2])]
    exit_h = (non.hours_in_icu + non.time_to_event).groupby(non.stay_id).min()
    ns_stay, ns_h = non.stay_id.to_numpy(), non.hours_in_icu.to_numpy(float)
    stays_sorted = np.sort(exit_h.index.to_numpy())
    exit_arr = exit_h.loc[stays_sorted].to_numpy()
    first_h = non.groupby("stay_id").hours_in_icu.min().loc[stays_sorted].to_numpy()
    pos = np.searchsorted(stays_sorted, ns_stay)
    rng = np.random.default_rng(SEED)
    pairs = []
    for c in np.sort(cases):
        H = float(oh.loc[c])
        win = (H - ns_h > 0) & (H - ns_h <= 6)
        has_win = np.zeros(len(stays_sorted), bool)
        has_win[np.unique(pos[win])] = True
        eligible = stays_sorted[(exit_arr > H) & (H - first_h > 24) & has_win]
        if len(eligible):
            for s in rng.choice(eligible, size=min(5, len(eligible)), replace=False):
                pairs.append((c, int(s), H))
    return pd.DataFrame(pairs, columns=["case_stay", "control_stay", "index_hour"])
