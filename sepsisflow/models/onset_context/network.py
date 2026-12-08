"""Clustering network of the onset contexts.

A projection network maps the standardised patient state at onset to a
64-dimensional embedding z, and a Student-t cluster head assigns z softly to K
centres. The decoder, which reconstructs the state from z, belongs to the fitted
model (deep embedded clustering with local structure preservation, IDEC; Guo et
al., IJCAI 2017) and is not used for assignment.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from ..clustering import StudentTClusterHead


class OnsetContextModel(nn.Module):
    """Projection network 256-128-64, decoder 64-128-256 and a Student-t cluster head."""

    def __init__(
        self,
        input_dim: int = 256,
        projection_dims: Sequence[int] = (256, 128, 64),
        decoder_dims: Sequence[int] = (64, 128, 256),
        dropout: float = 0.1,
        n_clusters: Optional[int] = None,
    ):
        super().__init__()
        p = tuple(int(x) for x in projection_dims)
        d = tuple(int(x) for x in decoder_dims)
        if p[0] != int(input_dim) or d[0] != p[2] or d[2] != p[0]:
            raise ValueError(f"Inconsistent dimensions: input {input_dim}, projection {p}, decoder {d}")
        self.input_dim, self.latent_dim = p[0], p[2]
        self.encoder = nn.Sequential(
            nn.Linear(p[0], p[1]), nn.LayerNorm(p[1]), nn.GELU(), nn.Dropout(dropout), nn.Linear(p[1], p[2])
        )
        self.decoder = nn.Sequential(
            nn.Linear(d[0], d[1]), nn.LayerNorm(d[1]), nn.GELU(), nn.Linear(d[1], d[2])
        )
        self.cluster: Optional[StudentTClusterHead] = None
        if n_clusters is not None:
            self.cluster = StudentTClusterHead(self.latent_dim, int(n_clusters))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encoder(x)
        out = {"z": z, "recon": self.decoder(z)}
        if self.cluster is not None:
            out["q"] = self.cluster(z)
        return out
