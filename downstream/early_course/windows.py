"""Six-hour windows around onset, from 48 h before to 72 h after."""
from __future__ import annotations

import numpy as np

EDGES = np.arange(-48, 73, 6)        # 20 windows; the last one is closed at 72 h
N_WINDOWS = 20


def window_of(hours_from_onset) -> np.ndarray:
    tau = np.asarray(hours_from_onset)
    w = np.floor((tau + 48) / 6).astype(int)
    w[tau == 72] = 19
    return w


def window_label(k: int) -> str:
    return f"[{EDGES[k]},{EDGES[k + 1]}{']' if k == 19 else ')'}"
