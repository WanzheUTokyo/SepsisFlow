"""Frozen early-course assignment from the released weights."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from ...constants import EARLY_COURSES, WEIGHTS_DIR
from .network import EarlyCourseModel


class EarlyCourseAssigner:
    """Frozen early-course assignment from the trajectory tensor."""

    def __init__(self, model: EarlyCourseModel, classes: Sequence[str] = EARLY_COURSES, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.classes = tuple(classes)

    @classmethod
    def from_pretrained(cls, weights_dir: Optional[str | Path] = None, device: str = "cpu") -> "EarlyCourseAssigner":
        from safetensors.torch import load_file

        weights_dir = Path(weights_dir) if weights_dir is not None else WEIGHTS_DIR / "early_course"
        config = json.loads((weights_dir / "config.json").read_text())
        a = config["architecture"]
        model = EarlyCourseModel(
            input_dim=a["input_dim"], max_hours=a["max_hours"], n_continuous_targets=a["n_continuous_targets"],
            n_binary_targets=a["n_binary_targets"], categorical_target_classes=a["categorical_target_classes"],
            hidden_per_direction=a["hidden_per_direction"], latent_dim=a["latent_dim"], dropout=a["dropout"],
            decoder_hidden_dims=a["decoder_hidden_dims"], n_clusters=a["n_clusters"],
        )
        model.load_state_dict(load_file(str(weights_dir / "trajectory_clustering.safetensors")), strict=True)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        classes = [config["classes"][str(i)] for i in range(a["n_clusters"])]
        return cls(model, classes, device)

    @torch.inference_mode()
    def assign(self, trajectory: np.ndarray, valid: np.ndarray, batch_size: int = 64) -> dict[str, np.ndarray]:
        """Early course of each patient.

        ``trajectory`` float32 [n, 72, 258]; ``valid`` bool [n, 72], the valid
        observation prefix. Returns ``course`` (class index), ``name``, the soft
        assignment ``q`` [n, 3] and the trajectory representation ``z`` [n, 256].
        """
        qs, zs = [], []
        for i in range(0, len(trajectory), batch_size):
            x = torch.from_numpy(np.array(trajectory[i:i + batch_size], dtype=np.float32)).to(self.device)
            v = torch.from_numpy(np.array(valid[i:i + batch_size], dtype=bool)).to(self.device)
            z = self.model.encode(x, v)
            qs.append(self.model.cluster(z).cpu().numpy().astype(np.float64))
            zs.append(z.cpu().numpy())
        q = np.concatenate(qs) if qs else np.empty((0, len(self.classes)))
        z = np.concatenate(zs) if zs else np.empty((0, self.model.latent_dim), np.float32)
        course = q.argmax(1)
        return {"course": course, "name": np.asarray(self.classes, dtype=object)[course], "q": q, "z": z}
