"""Discrete-time competing-risk head of the patient-state network.

The 72 h after a scoring hour are divided into 72 one-hour intervals. For each
interval a softmax gives the conditional probabilities of no event, sepsis onset
and ICU death, which define the overall survival function and the cause-specific
cumulative incidence functions (Lee et al., DeepHit, AAAI 2018).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CompetingRiskHead(nn.Module):
    """Patient state [B, H] -> per-interval event probabilities and cumulative incidence."""

    def __init__(self, hidden_dim: int, n_intervals: int = 72, n_competing_risks: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_intervals = n_intervals
        self.n_competing_risks = n_competing_risks
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.hazard_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 4, n_intervals),
            )
            for _ in range(n_competing_risks)
        ])
        self.no_event_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, n_intervals),
        )

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns
            event_probs         [B, K + 1, T]  per interval: no event, cause 1 (sepsis onset), cause 2 (ICU death)
            log_event_probs     [B, K + 1, T]
            overall_survival    [B, T]         S(t) = prod_{s <= t} P(no event | s)
            cause_specific_cif  [B, K, T]      F_k(t) = sum_{s <= t} P(cause k | s) S(s - 1)
            risk_6h / risk_12h / risk_24h      [B, K]
        Because the softmax closes over the outcomes, sum_k F_k(T) + S(T) = 1.
        """
        shared = self.shared(h)
        cause_logits = [head(shared) for head in self.hazard_heads]
        logits = torch.stack([self.no_event_head(shared)] + cause_logits, dim=1)
        event_probs = F.softmax(logits, dim=1)
        log_event_probs = F.log_softmax(logits, dim=1)
        overall_survival = torch.exp(torch.cumsum(log_event_probs[:, 0, :], dim=-1))
        survival_before = torch.cat(
            [torch.ones(h.shape[0], 1, device=h.device, dtype=overall_survival.dtype), overall_survival[:, :-1]],
            dim=-1,
        )
        cif = torch.cumsum(event_probs[:, 1:, :] * survival_before.unsqueeze(1), dim=-1)
        return {
            "event_probs": event_probs,
            "log_event_probs": log_event_probs,
            "overall_survival": overall_survival,
            "cause_specific_cif": cif,
            "risk_6h": cif[:, :, min(5, self.n_intervals - 1)],
            "risk_12h": cif[:, :, min(11, self.n_intervals - 1)],
            "risk_24h": cif[:, :, min(23, self.n_intervals - 1)],
        }
