"""Constants shared by the SepsisFlow models and inference pipelines."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# The frozen weights and inference parameters are in a gated repository on the Hugging Face Hub.
# They are read from weights/ in the repository root, or from the directory named by SEPSISFLOW_WEIGHTS.
WEIGHTS_REPO_ID = "Wanzhe1/SepsisFlow"
WEIGHTS_DIR = Path(os.environ.get("SEPSISFLOW_WEIGHTS", REPO_ROOT / "weights"))
CONTEXT_LENGTH = 4096
EVENT_BUDGET = CONTEXT_LENGTH - 3          # [CLS] [BOS] events ... [EOS]
ENCODER_HIDDEN_DIM = 768

# Hourly clinical feature frame.
N_FRAME_FEATURES = 1696
RESPIRATORY_SUPPORT_LEVEL_COLUMNS = tuple(range(811, 830))   # 19 columns, 0-based
N_RISK_FRAME_FEATURES = N_FRAME_FEATURES - len(RESPIRATORY_SUPPORT_LEVEL_COLUMNS)   # 1,677
N_EVENT_COMPONENTS = 32
N_RISK_INPUTS = N_RISK_FRAME_FEATURES + 1 + N_EVENT_COMPONENTS                     # 1,710

HORIZONS = (6, 12, 24)                     # hours
STATE_DIM = 256
N_INTERVALS = 72                           # one-hour intervals of the competing-risk head

ONSET_CONTEXTS = ("Late ICU onset", "Early onset, non-CVICU", "Early onset, CVICU")
EARLY_COURSES = ("De-escalating", "Early ICU discharge", "Persistent organ support")

# The 31 vital-sign, laboratory and blood-gas concepts of the event stream and
# their codes in the vocabulary of the pretrained tokeniser.
EVENT_CONCEPTS = {
    "respiratory_rate": "LOINC/9279-1", "heart_rate": "LOINC/8867-4", "spo2": "LOINC/20564-1",
    "sbp_noninvasive": "LOINC/8480-6", "dbp_noninvasive": "LOINC/8462-4", "body_temperature": "LOINC/8310-5",
    "potassium": "LOINC/2823-3", "sodium": "LOINC/2951-2", "chloride": "LOINC/2075-0",
    "bicarbonate": "LOINC/1959-6", "urea_nitrogen": "LOINC/3094-0", "hemoglobin": "LOINC/718-7",
    "wbc_count": "LOINC/6690-2", "ph": "LOINC/11558-4", "paco2": "LOINC/11557-6",
    "ptt": "LOINC/14979-9", "inr": "LOINC/6301-6", "lactate": "LOINC/2518-9",
    "creatinine": "LOINC/2160-0", "platelet_count": "LOINC/777-3", "bilirubin_total": "LOINC/1975-2",
    "map": "LOINC/8478-0", "pao2": "LOINC/11556-8", "fio2": "LOINC/3150-0",
    "glucose": "LOINC/2345-7", "albumin": "LOINC/1751-7", "ast": "LOINC/1920-8",
    "alt": "LOINC/1742-6", "base_excess": "LOINC/11555-0", "hematocrit": "LOINC/4544-3",
    "pt": "LOINC/5902-2",
}


def icu_time_channel(hours_since_icu_admission):
    """ICU-time channel: log1p(clip(t, 0, 72)) / log1p(72), with t in hours since ICU admission (float32)."""
    import numpy as np

    hours = np.asarray(hours_since_icu_admission, dtype=np.float32)
    return (np.log1p(np.clip(hours, 0, 72)) / np.log1p(72)).astype(np.float32)
