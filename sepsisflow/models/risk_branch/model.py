"""The frozen risk branch: event PCA, three LightGBM classifiers, calibrators and alarm threshold."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from ...constants import HORIZONS, WEIGHTS_DIR
from .alarm import first_alarms
from .calibration import platt_apply
from .event_pca import EventPCA
from .input_layout import assemble_inputs


class RiskBranch:
    """Frozen risk branch: event PCA, three LightGBM boosters, calibrators and alarm rule."""

    def __init__(self, boosters: Mapping[int, object], pca: EventPCA, config: Optional[dict] = None):
        self.boosters = dict(boosters)
        self.pca = pca
        self.config = config or {}

    @classmethod
    def from_pretrained(cls, weights_dir: Optional[str | Path] = None) -> "RiskBranch":
        import lightgbm as lgb

        weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR / "risk_branch"
        config = json.loads((weights_dir / "config.json").read_text())
        boosters = {
            int(h): lgb.Booster(model_file=str(weights_dir / spec["file"])) for h, spec in config["boosters"].items()
        }
        return cls(boosters, EventPCA.load(weights_dir / config["event_pca"]["file"]), config)

    # ------------------------------------------------------------- prediction
    def predict_from_inputs(self, inputs: np.ndarray, horizons: Sequence[int] = HORIZONS) -> dict[int, np.ndarray]:
        """Uncalibrated probabilities {horizon: float64 [n]} from the assembled 1,710 inputs."""
        out = {}
        for h in horizons:
            booster = self.boosters[h]
            if booster.num_feature() != inputs.shape[1]:
                raise ValueError(f"The {h}-h booster expects {booster.num_feature()} inputs, got {inputs.shape[1]}")
            raw = booster.predict(inputs, raw_score=True).astype(np.float64)
            out[h] = 1.0 / (1.0 + np.exp(-raw))
        return out

    def event_components(self, event_representations: np.ndarray) -> np.ndarray:
        """32 event components of e(t) [n, 768]."""
        return self.pca.transform(event_representations)

    def predict(
        self,
        frame_features: np.ndarray,
        icu_time: np.ndarray,
        event_representations: np.ndarray,
        horizons: Sequence[int] = HORIZONS,
    ) -> dict[int, np.ndarray]:
        """Uncalibrated risks from the hourly frame [n, 1696], the ICU-time channel [n]
        and the encoder representations e(t) [n, 768]."""
        components = self.event_components(event_representations)
        return self.predict_from_inputs(assemble_inputs(frame_features, icu_time, components), horizons)

    # ------------------------------------------------- calibration and alarms
    def calibrate(self, probability: np.ndarray, horizon: int) -> np.ndarray:
        """Platt-scaled probability. Calibration does not change the ranking and is
        used for calibration analyses and decision curves only."""
        p = self.config["calibration"]["by_horizon"][str(horizon)]
        return platt_apply(probability, p["intercept"], p["slope"])

    @property
    def alarm_threshold(self) -> float:
        """Threshold on the uncalibrated 24-h output (0.31 first alarms per patient-day
        on the alarm-development subset)."""
        return float(self.config["alarm_rule"]["threshold"])

    def alarms(self, stay_id: np.ndarray, order_within_stay: np.ndarray, risk_24h: np.ndarray,
               threshold: Optional[float] = None) -> dict:
        return first_alarms(stay_id, order_within_stay, risk_24h,
                            self.alarm_threshold if threshold is None else threshold)
