"""Sequence autoencoder of the early courses.

A two-layer bidirectional LSTM (128 hidden units per direction) with attention
pooling gives a 256-dimensional trajectory representation, and a Student-t
cluster head assigns it softly to the three early courses. The decoder, which
reconstructs the observed values from the representation, belongs to the fitted
model and is not used for assignment. No outcome entered the fit.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..clustering import StudentTClusterHead


class TrajectoryEncoder(nn.Module):
    """Hourly trajectory [B, T, D] with a valid-hour prefix mask [B, T] -> representation [B, 256]."""

    def __init__(self, input_dim: int, hidden_per_direction: int = 128, n_layers: int = 2,
                 dropout: float = 0.1, latent_dim: int = 256):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_per_direction, n_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        out_dim = hidden_per_direction * 2
        if out_dim != int(latent_dim):
            raise ValueError(f"2 x hidden_per_direction ({out_dim}) must equal latent_dim ({latent_dim})")
        self.attn = nn.Sequential(nn.Linear(out_dim, hidden_per_direction), nn.Tanh(),
                                  nn.Linear(hidden_per_direction, 1))
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid = valid.bool()
        lengths = valid.sum(dim=1)
        if int(lengths.min()) < 1:
            raise ValueError("Every trajectory must have at least one valid hour")
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        w = self.attn(h).squeeze(-1)
        w = w.masked_fill(~valid, torch.finfo(w.dtype).min)
        w = torch.softmax(w, dim=-1)
        w = w * valid.to(w.dtype)                       # exact zero on padded hours
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-12)
        return torch.bmm(w.unsqueeze(1), h).squeeze(1)


class TrajectoryDecoder(nn.Module):
    """Representation [B, 256] -> per-hour reconstruction outputs [B, T, n_outputs]."""

    def __init__(self, latent_dim: int, max_hours: int, n_outputs: int,
                 hidden_dims: Sequence[int] = (512, 1024), dropout: float = 0.1):
        super().__init__()
        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        self.max_hours, self.n_outputs = int(max_hours), int(n_outputs)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, h1), nn.LayerNorm(h1), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.LayerNorm(h2), nn.GELU(),
            nn.Linear(h2, self.max_hours * self.n_outputs))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).reshape(z.shape[0], self.max_hours, self.n_outputs)


class EarlyCourseModel(nn.Module):
    """Sequence autoencoder with a Student-t cluster head.

    The decoder output per hour is the concatenation of the continuous targets,
    the binary-target logits and the class logits of each categorical target.
    """

    def __init__(
        self,
        input_dim: int = 258,
        max_hours: int = 72,
        n_continuous_targets: int = 46,
        n_binary_targets: int = 5,
        categorical_target_classes: Sequence[int] = (4, 44, 5),
        hidden_per_direction: int = 128,
        latent_dim: int = 256,
        dropout: float = 0.1,
        decoder_hidden_dims: Sequence[int] = (512, 1024),
        n_clusters: Optional[int] = None,
    ):
        super().__init__()
        self.n_cont = int(n_continuous_targets)
        self.n_bin = int(n_binary_targets)
        self.cat_classes = tuple(int(n) for n in categorical_target_classes)
        self.n_outputs = self.n_cont + self.n_bin + sum(self.cat_classes)
        self.encoder = TrajectoryEncoder(input_dim, hidden_per_direction, 2, dropout, latent_dim)
        self.latent_dim = self.encoder.out_dim
        self.decoder = TrajectoryDecoder(self.latent_dim, max_hours, self.n_outputs, decoder_hidden_dims, dropout)
        self.cluster: Optional[StudentTClusterHead] = None
        if n_clusters is not None:
            self.cluster = StudentTClusterHead(self.latent_dim, int(n_clusters))

    def encode(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, valid)

    def split_outputs(self, raw: torch.Tensor) -> dict:
        """Split the per-hour head into continuous values, binary logits and class logits."""
        i = 0
        out = {"cont": raw[:, :, i:i + self.n_cont] if self.n_cont else None}
        i += self.n_cont
        out["bin_logit"] = raw[:, :, i:i + self.n_bin] if self.n_bin else None
        i += self.n_bin
        out["cat_logits"] = []
        for n in self.cat_classes:
            out["cat_logits"].append(raw[:, :, i:i + n])
            i += n
        return out

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> dict:
        z = self.encode(x, valid)
        out = {"z": z}
        out.update(self.split_outputs(self.decoder(z)))
        if self.cluster is not None:
            out["q"] = self.cluster(z)
        return out
