"""Hourly sepsis risk and alarms from the frozen risk branch.

    scoring inputs + event representations e(t)
        -> 32 event components (frozen PCA)
        -> 1,710 inputs -> LightGBM -> risk of first sepsis onset within 6, 12 and 24 h
        -> one alarm per stay at the first hour the uncalibrated 24-h risk reaches the threshold

Usage
    python -m sepsisflow.inference.risk \\
        --inputs path/to/scoring_inputs --embeddings path/to/event_embeddings.npy \\
        --output path/to/risk.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from ..constants import ENCODER_HIDDEN_DIM, HORIZONS
from ..models.risk_branch import RiskBranch
from .inputs import ScoringInputs


def predict_risk(inputs: ScoringInputs, event_representations: np.ndarray, model: Optional[RiskBranch] = None,
                 threshold: Optional[float] = None):
    """Risk table with one row per scoring hour.

    Columns: stay_id, pred_index, risk_{6,12,24}h (uncalibrated),
    calibrated_risk_{6,12,24}h (Platt scaling) and first_alarm (True at the one
    scoring hour of a stay at which its alarm is raised).
    """
    import pandas as pd

    model = model or RiskBranch.from_pretrained()
    if event_representations.shape != (len(inputs), ENCODER_HIDDEN_DIM):
        raise ValueError(f"event representations must be [{len(inputs)}, {ENCODER_HIDDEN_DIM}], "
                         f"got {event_representations.shape}")
    risk = model.predict(inputs.features, inputs.icu_time, event_representations)
    table = pd.DataFrame({"stay_id": inputs.stay_id, "pred_index": inputs.pred_index})
    for h in HORIZONS:
        table[f"risk_{h}h"] = risk[h]
    for h in HORIZONS:
        table[f"calibrated_risk_{h}h"] = model.calibrate(risk[h], h)
    alarm_rows = model.alarms(inputs.stay_id, inputs.pred_index, risk[24], threshold)
    table["first_alarm"] = False
    table.loc[list(alarm_rows.values()), "first_alarm"] = True
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="SepsisFlow hourly risk and alarms")
    parser.add_argument("--inputs", required=True, help="directory of model-ready scoring inputs")
    parser.add_argument("--embeddings", required=True, help="event representations [n, 768] (.npy)")
    parser.add_argument("--output", required=True, help="output parquet")
    parser.add_argument("--weights", default=None, help="risk-branch weight directory (default: weights/risk_branch)")
    parser.add_argument("--threshold", type=float, default=None, help="alarm threshold on the uncalibrated 24-h risk")
    args = parser.parse_args()

    inputs = ScoringInputs.load(args.inputs)
    model = RiskBranch.from_pretrained(args.weights)
    table = predict_risk(inputs, np.load(args.embeddings, mmap_mode="r"), model, args.threshold)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output, index=False)
    print(f"wrote {output}: {len(table)} scoring hours, {int(table.first_alarm.sum())} alarms "
          f"in {table.stay_id.nunique()} stays")


if __name__ == "__main__":
    main()
