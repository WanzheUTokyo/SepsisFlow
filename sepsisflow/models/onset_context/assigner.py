"""Frozen onset-context assignment from the released weights."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from ...constants import ONSET_CONTEXTS, WEIGHTS_DIR
from .consensus import consensus_affinity
from .network import OnsetContextModel


def load_state_scaler(weights_dir: Optional[str | Path] = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean and scale of the patient state at onset in the discovery set (float64)."""
    weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR / "onset_context"
    with np.load(weights_dir / "state_scaler.npz") as z:
        return z["mean"].astype(np.float64), z["scale"].astype(np.float64)


class OnsetContextAssigner:
    """Frozen onset-context assignment: scaler, five seed models and the consensus table."""

    def __init__(self, models: Sequence[OnsetContextModel], mean: np.ndarray, scale: np.ndarray,
                 frequency: np.ndarray, classes: Sequence[str] = ONSET_CONTEXTS, device: str = "cpu"):
        self.device = torch.device(device)
        self.models = [m.to(self.device).eval() for m in models]
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.frequency = np.asarray(frequency, dtype=np.float64)
        self.classes = tuple(classes)
        self.k = self.frequency.shape[1]

    @classmethod
    def from_pretrained(cls, weights_dir: Optional[str | Path] = None, device: str = "cpu") -> "OnsetContextAssigner":
        from safetensors.torch import load_file

        weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR / "onset_context"
        config = json.loads((weights_dir / "config.json").read_text())
        arch = config["architecture"]
        models = []
        for seed in config["seeds"]:
            model = OnsetContextModel(arch["input_dim"], arch["projection_dims"], arch["decoder_dims"],
                                      arch["dropout"], arch["n_clusters"])
            model.load_state_dict(load_file(str(weights_dir / config["files"][str(seed)])), strict=True)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            models.append(model)
        mean, scale = load_state_scaler(weights_dir)
        classes = [config["classes"][str(i)] for i in range(arch["n_clusters"])]
        return cls(models, mean, scale, np.asarray(config["consensus"]["seed_label_frequency"]), classes, device)

    def standardise(self, h: np.ndarray) -> np.ndarray:
        """(h - mean) / scale with the statistics of the discovery set, as float32."""
        return ((np.asarray(h, dtype=np.float64) - self.mean) / self.scale).astype(np.float32)

    @torch.no_grad()
    def seed_assignments(self, h: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Soft assignments [n_seeds, n, k] of the five seed models."""
        x = torch.from_numpy(self.standardise(h))
        out = []
        for model in self.models:
            q = [model(x[i:i + batch_size].to(self.device))["q"].cpu() for i in range(0, len(x), batch_size)]
            out.append(torch.cat(q).numpy())
        return np.stack(out)

    def assign(self, h: np.ndarray) -> dict[str, np.ndarray]:
        """Onset context of each patient from the patient state h(T0-) [n, 256].

        Returns ``context`` (class index), ``name``, ``affinity`` [n, k],
        ``membership`` (affinity normalised to sum to 1) and ``seed_labels`` [n_seeds, n].
        """
        labels = self.seed_assignments(h).argmax(2)
        affinity = consensus_affinity(self.frequency, labels)
        context = affinity.argmax(1)
        denom = affinity.sum(1, keepdims=True)
        membership = np.divide(affinity, denom, out=np.full_like(affinity, 1 / self.k), where=denom != 0)
        return {"context": context, "name": np.asarray(self.classes, dtype=object)[context],
                "affinity": affinity, "membership": membership, "seed_labels": labels}
