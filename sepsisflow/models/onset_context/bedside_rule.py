"""Two-question bedside summary of the onset contexts."""
from __future__ import annotations

import numpy as np


def two_question_rule(onset_hours_after_icu_admission: np.ndarray, first_icu_is_cvicu: np.ndarray) -> np.ndarray:
    """Bedside summary of the onset contexts.

    Did onset occur within 12 h of ICU admission? If so, was the first ICU the
    cardiac vascular ICU? Returns the context index: 0 Late ICU onset,
    1 Early onset, non-CVICU, 2 Early onset, CVICU.
    """
    early = np.asarray(onset_hours_after_icu_admission, dtype=np.float64) < 12.0
    cvicu = np.asarray(first_icu_is_cvicu, dtype=bool)
    return np.where(~early, 0, np.where(cvicu, 2, 1)).astype(np.int64)
