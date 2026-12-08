"""Model-ready inputs of the SepsisFlow inference pipelines.

A directory of scoring inputs holds

    features.npy      float32 [n, 1696]   hourly clinical feature frame, one row per scoring hour,
                                          already imputed, clipped and standardised with the
                                          development-set statistics (column order:
                                          weights/hourly_features/feature_names.json)
    index.parquet     one row per scoring hour, aligned with features.npy:
                        stay_id, pred_index          key of the scoring hour
                        hours_in_icu                 hours since ICU admission
                        event_start, event_stop      half-open range in tokens.npy of the events of
                                                     this stay that are visible at the scoring hour
    tokens.npy        int32 [n_events]    event tokens of all stays, each stay contiguous and
                                          ordered by the time its records became visible
    token_meta.json   {"cls_id", "bos_id", "eos_id", "pad_id"} of the tokeniser

Every record enters at its visibility time, the later of its measurement time
and its entry time; antimicrobial orders and cultures enter no input.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..constants import CONTEXT_LENGTH, EVENT_BUDGET, N_FRAME_FEATURES, icu_time_channel


@dataclass
class ScoringInputs:
    features: np.ndarray            # [n, 1696] float32 (memory-mapped)
    stay_id: np.ndarray             # [n] int64
    pred_index: np.ndarray          # [n] int64
    icu_time: np.ndarray            # [n] float32, ICU-time channel
    event_start: np.ndarray         # [n] int64
    event_stop: np.ndarray          # [n] int64
    tokens: np.ndarray              # [n_events] int (memory-mapped)
    token_meta: dict

    def __len__(self) -> int:
        return len(self.stay_id)

    @classmethod
    def load(cls, directory: str | Path) -> "ScoringInputs":
        import pandas as pd

        directory = Path(directory)
        index = pd.read_parquet(directory / "index.parquet")
        features = np.load(directory / "features.npy", mmap_mode="r")
        if features.shape != (len(index), N_FRAME_FEATURES) or features.dtype != np.float32:
            raise ValueError(f"features.npy must be float32 [{len(index)}, {N_FRAME_FEATURES}], got "
                             f"{features.dtype} {features.shape}")
        if index.duplicated(["stay_id", "pred_index"]).any():
            raise ValueError("index.parquet has duplicated (stay_id, pred_index) keys")
        if "hours_context" in index.columns:
            icu_time = index["hours_context"].to_numpy(np.float32)
        else:
            icu_time = icu_time_channel(index["hours_in_icu"].to_numpy())
        tokens = np.load(directory / "tokens.npy", mmap_mode="r")
        start = index["event_start"].to_numpy(np.int64)
        stop = index["event_stop"].to_numpy(np.int64)
        if not ((0 <= start) & (start <= stop) & (stop <= len(tokens))).all():
            raise ValueError("event_start / event_stop fall outside tokens.npy")
        return cls(
            features=features,
            stay_id=index["stay_id"].to_numpy(np.int64),
            pred_index=index["pred_index"].to_numpy(np.int64),
            icu_time=icu_time,
            event_start=start,
            event_stop=stop,
            tokens=tokens,
            token_meta=json.loads((directory / "token_meta.json").read_text()),
        )


def token_window(tokens: np.ndarray, start: int, stop: int, meta: dict,
                 length: int = CONTEXT_LENGTH) -> tuple[np.ndarray, np.ndarray, int]:
    """Sequence of one scoring hour: [CLS] [BOS] + the last <= 4,093 visible events + [EOS].

    Returns (input_ids [length], attention_mask [length], number of events kept).
    """
    start, stop = int(start), int(stop)
    count = min(stop - start, EVENT_BUDGET)
    ids = np.full(length, meta["pad_id"], dtype=np.int64)
    ids[:2] = [meta["cls_id"], meta["bos_id"]]
    ids[2:2 + count] = tokens[stop - count:stop]
    ids[2 + count] = meta["eos_id"]
    attention = (np.arange(length) < count + 3).astype(np.int64)
    return ids, attention, count
