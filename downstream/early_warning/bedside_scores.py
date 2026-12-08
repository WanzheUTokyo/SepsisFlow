"""Bedside scores at every scoring hour: qSOFA, SIRS and NEWS2.

Each component takes the most recent value recorded in the 24 h before the
scoring hour under the same visibility rule as the model inputs; a missing
component scores 0. As alarm rules, a stay alarms at the first hour reaching
NEWS2 >= 5, NEWS2 >= 7, qSOFA >= 2 or SIRS >= 2.

Input: one row per scoring hour with the most recent values (NaN when absent)
    rr        respiratory rate (breaths/min)       sbp    systolic blood pressure (mmHg; the more recent of
    gcs       Glasgow Coma Scale total                    the non-invasive and the arterial measurement)
    temp      temperature (deg C)                  hr     heart rate (beats/min)
    paco2     arterial PaCO2 (mmHg)                wbc    white-cell count (10^9/L)
    bands     band forms (%)                       spo2   SpO2 (%)
    o2_supplemental   True when the most recent oxygen record within 24 h shows supplemental oxygen
                      (FiO2 > 0.21, a respiratory-support device, or oxygen flow > 0)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _band(x, edges, points) -> np.ndarray:
    """Score by band: ``edges`` are inclusive upper bounds, ``points`` has len(edges) + 1 entries; NaN scores 0."""
    x = np.asarray(x, float)
    out = np.select([x <= e for e in edges], points[:-1], points[-1])
    return np.where(np.isfinite(x), out, 0).astype(int)


def supplemental_oxygen(fio2, fio2_age, support_level, support_level_age, oxygen_flow, oxygen_flow_age):
    """Supplemental-oxygen flag from the most recent oxygen-related record within 24 h.

    ``*_age`` are hours since each record (NaN when there is none). Returns
    (observed, supplemental): the most recent record decides.
    """
    ages = np.column_stack([np.asarray(fio2_age, float), np.asarray(support_level_age, float),
                            np.asarray(oxygen_flow_age, float)])
    indicator = np.column_stack([np.asarray(fio2, float) > 0.21, np.asarray(support_level, float) >= 1,
                                 np.asarray(oxygen_flow, float) > 0])
    observed = np.isfinite(ages)
    best = np.where(observed, ages, np.inf).min(axis=1)
    at_best = observed & np.isclose(ages, best[:, None], rtol=0, atol=1e-9)
    return observed.any(axis=1), (at_best & indicator).any(axis=1)


def bedside_scores(values: pd.DataFrame) -> pd.DataFrame:
    """qSOFA, SIRS and NEWS2 (Royal College of Physicians 2017, SpO2 scale 1) with their components."""
    v = values
    out = pd.DataFrame(index=v.index)
    # qSOFA
    out["q_rr"] = (v.rr >= 22).astype(int)
    out["q_sbp"] = (v.sbp <= 100).astype(int)
    out["q_gcs"] = (v.gcs < 15).astype(int)
    out["qsofa"] = out.q_rr + out.q_sbp + out.q_gcs
    # SIRS
    out["s_temp"] = ((v.temp > 38.0) | (v.temp < 36.0)).astype(int)
    out["s_hr"] = (v.hr > 90).astype(int)
    out["s_resp"] = ((v.rr > 20) | (v.paco2 < 32)).astype(int)
    out["s_wbc"] = ((v.wbc > 12) | (v.wbc < 4) | (v.bands > 10)).astype(int)
    out["sirs"] = out.s_temp + out.s_hr + out.s_resp + out.s_wbc
    # NEWS2
    out["n_rr"] = _band(v.rr, [8, 11, 20, 24], [3, 1, 0, 2, 3])
    out["n_spo2"] = _band(v.spo2, [91, 93, 95], [3, 2, 1, 0])
    out["n_o2"] = np.where(np.asarray(v.o2_supplemental, bool), 2, 0)
    out["n_sbp"] = _band(v.sbp, [90, 100, 110, 219], [3, 2, 1, 0, 3])
    out["n_hr"] = _band(v.hr, [40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3])
    out["n_cons"] = np.where(v.gcs < 15, 3, 0)
    out["n_temp"] = _band(v.temp, [35.0, 36.0, 38.0, 39.0], [3, 1, 0, 1, 2])
    out["news2"] = out[["n_rr", "n_spo2", "n_o2", "n_sbp", "n_hr", "n_cons", "n_temp"]].sum(axis=1)
    return out
