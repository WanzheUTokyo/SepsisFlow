"""Layout of the 1,710 inputs of the risk branch.

    1,677 hourly clinical features   the feature frame without the 19 respiratory-support level columns
    ICU-time channel                 log1p(clip(t, 0, 72)) / log1p(72)
    32 event components              principal components of the encoder representation
"""
from __future__ import annotations

import numpy as np

from ...constants import N_EVENT_COMPONENTS, N_FRAME_FEATURES, RESPIRATORY_SUPPORT_LEVEL_COLUMNS

KEPT_FRAME_COLUMNS = np.array(
    [i for i in range(N_FRAME_FEATURES) if i not in set(RESPIRATORY_SUPPORT_LEVEL_COLUMNS)], dtype=np.int64
)


def input_names() -> list[str]:
    """Column names of the 1,710 inputs, in model order."""
    return ([f"f{i:04d}" for i in KEPT_FRAME_COLUMNS] + [f"f{N_FRAME_FEATURES:04d}"]
            + [f"fm_pc{j + 1:02d}" for j in range(N_EVENT_COMPONENTS)])


def assemble_inputs(
    frame_features: np.ndarray,
    icu_time: np.ndarray,
    event_components: np.ndarray,
    block: int = 100_000,
) -> np.ndarray:
    """float32 [n, 1710]: kept frame columns (frozen order), ICU-time channel, event components.

    ``frame_features`` is the model-ready hourly frame [n, 1696]; the 19
    respiratory-support level columns are dropped here.
    """
    n = len(icu_time)
    if frame_features.shape != (n, N_FRAME_FEATURES):
        raise ValueError(f"frame_features must be [n, {N_FRAME_FEATURES}], got {frame_features.shape}")
    if event_components.shape != (n, N_EVENT_COMPONENTS):
        raise ValueError(f"event_components must be [n, {N_EVENT_COMPONENTS}], got {event_components.shape}")
    k = len(KEPT_FRAME_COLUMNS)
    out = np.empty((n, k + 1 + N_EVENT_COMPONENTS), dtype=np.float32)
    for start in range(0, n, block):
        stop = min(start + block, n)
        out[start:stop, :k] = np.asarray(frame_features[start:stop])[:, KEPT_FRAME_COLUMNS]
    out[:, k] = np.asarray(icu_time, dtype=np.float32)
    out[:, k + 1:] = event_components
    if not np.isfinite(out).all():
        raise ValueError("Non-finite model inputs")
    return out
