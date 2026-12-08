"""Two-dimensional map of patient-state trajectories.

The display plane is a FastICA projection of the standardised onset state,
fitted on the discovery set. Hourly patient states from 48 h before to 72 h
after onset are projected onto it and averaged by early course in 6-h windows,
with a patient bootstrap for the mean path.

Usage
    python -m downstream.early_course.state_trajectory_map \\
        --discovery-onset-states disc_onset_states.npz --states test_states.npz \\
        --courses test_courses.parquet --output tables/

``disc_onset_states.npz`` holds h [n, 256] of the discovery cases at the last
score before onset; ``test_states.npz`` h, stay_id and hours_from_onset of every
scoring hour to display; ``test_courses.parquet`` stay_id and course.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sepsisflow.constants import EARLY_COURSES
from sepsisflow.models.onset_context import load_state_scaler

from ..statistics.bootstrap import REPEATS, bootstrap_multiplicities
from .windows import EDGES, N_WINDOWS, window_label, window_of


def standardise(h: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((h.astype(np.float64) - mean) / scale).astype(np.float32).astype(np.float64)


def fit_projection(discovery_onset_states: np.ndarray, mean: np.ndarray, scale: np.ndarray):
    """FastICA plane fitted on the standardised onset states of the discovery set."""
    from sklearn.decomposition import FastICA

    ica = FastICA(n_components=2, whiten="unit-variance", algorithm="parallel", fun="logcosh", max_iter=2000,
                  tol=1e-4, random_state=42)
    ica.fit(standardise(discovery_onset_states.astype(np.float32), mean, scale))
    return ica


def mean_paths(stay_id, hours_from_onset, xy, courses: pd.Series) -> pd.DataFrame:
    """Mean position of each course in every 6-h window with a patient-bootstrap 95% interval."""
    rows = pd.DataFrame({"stay_id": stay_id, "window": window_of(hours_from_onset), "x": xy[:, 0], "y": xy[:, 1]})
    rows = rows.merge(courses.rename("course").reset_index(), on="stay_id", how="inner")
    per_patient = rows.groupby(["stay_id", "course", "window"])[["x", "y"]].mean().reset_index()
    out = []
    for course in sorted(per_patient.course.unique()):
        g = per_patient.loc[per_patient.course.eq(course)]
        stays = np.sort(g.stay_id.unique())
        A = [g.pivot(index="stay_id", columns="window", values=c)
              .reindex(index=stays, columns=range(N_WINDOWS)).to_numpy()
             for c in ("x", "y")]
        M = [np.isfinite(a) for a in A]
        Z = [np.nan_to_num(a) for a in A]
        multiplicity = bootstrap_multiplicities(len(stays))
        bs = [np.empty((REPEATS, N_WINDOWS)), np.empty((REPEATS, N_WINDOWS))]
        for i in range(REPEATS):
            w = multiplicity[:, i].astype(np.float64)[:, None]
            for j in range(2):
                den = (w * M[j]).sum(0)
                bs[j][i] = np.where(den > 0, (Z[j] * w * M[j]).sum(0) / np.where(den > 0, den, 1), np.nan)
        for k in range(N_WINDOWS):
            n = int(M[0][:, k].sum())
            q = [np.nanpercentile(b[:, k], [2.5, 97.5]) if n else [np.nan, np.nan] for b in bs]
            out.append({"course": EARLY_COURSES[int(course)], "window": window_label(k),
                        "hours_from_onset_mid": float(EDGES[k] + 3),
                        "n_patients": n, "n_patients_in_course": len(stays),
                        "x_mean": float(np.nanmean(A[0][:, k])) if n else np.nan,
                        "y_mean": float(np.nanmean(A[1][:, k])) if n else np.nan,
                        "x_ci_lower": float(q[0][0]), "x_ci_upper": float(q[0][1]),
                        "y_ci_lower": float(q[1][0]), "y_ci_upper": float(q[1][1])})
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Patient-state trajectory map")
    parser.add_argument("--discovery-onset-states", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--courses", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    mean, scale = load_state_scaler()
    with np.load(args.discovery_onset_states) as z:
        ica = fit_projection(z["h"], mean, scale)
    with np.load(args.states) as z:
        stay_id, tau, h = z["stay_id"], z["hours_from_onset"], z["h"]
    xy = ica.transform(standardise(h, mean, scale))
    courses = pd.read_parquet(args.courses).set_index("stay_id").course
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    mean_paths(stay_id, tau, xy, courses).to_csv(output / "state_mean_paths_by_course.csv", index=False)
    np.savez(output / "state_map_coordinates.npz", stay_id=stay_id, hours_from_onset=tau, xy=xy)
    print(f"projected {len(xy)} scoring hours of {len(np.unique(stay_id))} patients")


if __name__ == "__main__":
    main()
