"""Scoring frame of a cohort with its patient bootstrap.

A scoring frame holds one row per scoring hour with the columns
    subject_id, stay_id, pred_index, pred_time, hours_in_icu,
    time_to_event     hours from the scoring hour to the first of onset, ICU death and ICU discharge
    event_type        0 no event (ICU discharge), 1 sepsis onset, 2 ICU death (constant within a stay)
    label_6h, label_12h, label_24h    first onset within the horizon
and, for the comparison with bedside scores, qsofa, sirs and news2.

Units of analysis
    discrimination, calibration, net benefit   hourly scoring rows
    alarms                                     stays (first alarm of each stay)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ..statistics.bootstrap import PatientBootstrap, bootstrap_multiplicities

HORIZONS = (6, 12, 24)


def stay_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per stay. Exposure is the time at risk covered by the hourly scores."""
    f = frame.sort_values(["stay_id", "pred_time"]).copy()
    if f.duplicated(["stay_id", "pred_time"]).any():
        raise ValueError("Duplicate scoring time within a stay")
    if not (np.isfinite(f.time_to_event).all() and f.time_to_event.gt(0).all()):
        raise ValueError("time_to_event must be positive and finite")
    next_dt = (f.groupby("stay_id").pred_time.shift(-1) - f.pred_time).dt.total_seconds() / 3600
    exposure = np.minimum(1.0, f.time_to_event.to_numpy(float))      # one-hour scoring step
    has_next = next_dt.notna().to_numpy()
    exposure[has_next] = np.minimum(exposure[has_next], next_dt.to_numpy()[has_next])
    if not (exposure > 0).all():
        raise ValueError("Invalid scored exposure")
    f["_exposure"] = exposure
    g = f.groupby("stay_id", sort=True)
    for col in ("subject_id", "event_type"):
        if not g[col].nunique(dropna=False).eq(1).all():
            raise ValueError(f"Inconsistent stay-level {col}")
    t = g.agg(subject_id=("subject_id", "first"), event_type=("event_type", "first"),
              first_time=("pred_time", "first"), first_tte=("time_to_event", "first"),
              first_hour=("hours_in_icu", "first"), exposure=("_exposure", "sum"), n_points=("pred_time", "size"))
    t["case"] = t.event_type.eq(1)
    return t.reset_index()


@dataclass
class Cohort:
    """Scoring frame with its patient bootstrap. Rows are sorted by (stay_id, pred_time)."""

    frame: pd.DataFrame
    subjects: np.ndarray
    weights: np.ndarray
    patient: np.ndarray
    boot: PatientBootstrap
    stays: pd.DataFrame

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, seed: int = 42, repeats: int = 2000,
                   weights: Optional[np.ndarray] = None) -> "Cohort":
        frame = frame.sort_values(["stay_id", "pred_time"]).reset_index(drop=True)
        if frame.duplicated(["stay_id", "pred_index"]).any():
            raise ValueError("Duplicated (stay_id, pred_index) keys")
        subjects = np.sort(frame.subject_id.unique())
        if weights is None:
            weights = bootstrap_multiplicities(len(subjects), seed, repeats)
        return cls(frame=frame, subjects=subjects, weights=np.asarray(weights),
                   patient=np.searchsorted(subjects, frame.subject_id.to_numpy()),
                   boot=PatientBootstrap(subjects, weights), stays=stay_table(frame))

    def align(self, predictions: pd.DataFrame, columns: Sequence[str]) -> dict[str, np.ndarray]:
        """Columns of a prediction table (keys stay_id, pred_index) aligned to the frame rows."""
        m = self.frame[["stay_id", "pred_index"]].merge(predictions, on=["stay_id", "pred_index"], how="left",
                                                        validate="one_to_one")
        out = {}
        for c in columns:
            a = m[c].to_numpy(np.float64)
            if np.isnan(a).any():
                raise ValueError(f"{int(np.isnan(a).sum())} scoring hours lack {c}")
            out[c] = a
        return out

    def labels(self, horizon: int) -> np.ndarray:
        return self.frame[f"label_{horizon}h"].to_numpy(float)
