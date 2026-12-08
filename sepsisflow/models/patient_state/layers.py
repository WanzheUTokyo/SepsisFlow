"""Building blocks of the patient-state network."""
from __future__ import annotations

import torch
import torch.nn as nn


class TabularEncoder(nn.Module):
    """Hourly feature frame [B, D] -> h_tab [B, H]."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, out_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EventStreamProjector(nn.Module):
    """Event representation [B, 768] with the ICU-time channel [B] -> h_es [B, H]."""

    def __init__(self, encoder_hidden_dim: int = 768, out_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(encoder_hidden_dim + 1, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, event_representation: torch.Tensor, icu_time: torch.Tensor) -> torch.Tensor:
        if icu_time.dim() == 1:
            icu_time = icu_time.unsqueeze(-1)
        return self.net(torch.cat([event_representation, icu_time.float()], dim=-1))


class GatedFusion(nn.Module):
    """Element-wise gate g in [0, 1]^H: h = g * h_es + (1 - g) * h_tab."""

    def __init__(self, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h_tab: torch.Tensor, h_es: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.gate_mlp(torch.cat([h_tab, h_es], dim=-1)))
        return gate * h_es + (1.0 - gate) * h_tab, gate


class DirectHorizonHead(nn.Module):
    """Patient state -> logits of first sepsis onset within 6, 12 and 24 h."""

    def __init__(self, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)
