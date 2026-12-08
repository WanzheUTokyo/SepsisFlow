"""Event components: principal components of the encoder representation.

The event components are the first 32 principal components of the frozen
encoder representation e(t),

    z(t) = W (e(t) - mu),

with mu and W fitted on a stay-stratified 20% sample of the development set
(centring only, no scaling).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class EventPCA:
    """Centring-only principal component projection of the event representation."""

    mean: np.ndarray          # [768]
    components: np.ndarray    # [32, 768]

    @classmethod
    def load(cls, path: str | Path) -> "EventPCA":
        with np.load(path) as z:
            return cls(mean=z["mean"].astype(np.float64), components=z["components"].astype(np.float64))

    def transform(self, representations: np.ndarray, block: int = 200_000) -> np.ndarray:
        """z = (e - mean) @ components.T in float64, returned as float32."""
        n = representations.shape[0]
        out = np.empty((n, self.components.shape[0]), dtype=np.float32)
        for start in range(0, n, block):
            stop = min(start + block, n)
            chunk = np.asarray(representations[start:stop], dtype=np.float64)
            out[start:stop] = ((chunk - self.mean) @ self.components.T).astype(np.float32)
        return out
