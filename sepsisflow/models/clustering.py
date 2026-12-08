"""Student-t soft assignment shared by the onset contexts and the early courses.

Both clustering models embed a patient as a vector z and assign it softly to K
learned centres with a Student-t kernel (deep embedded clustering; Xie et al.,
ICML 2016):

    q_ik  ~  (1 + ||z_i - mu_k||^2 / alpha)^(-(alpha + 1) / 2)
"""
from __future__ import annotations

import torch
import torch.nn as nn

EPS = 1e-12
ALPHA = 1.0


def student_t_assignment(z: torch.Tensor, centroids: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    """q_ik proportional to (1 + ||z_i - mu_k||^2 / alpha)^(-(alpha + 1) / 2), row-normalised."""
    dist2 = torch.cdist(z.unsqueeze(0), centroids.unsqueeze(0)).squeeze(0).pow(2)
    num = (1.0 + dist2 / alpha).pow(-(alpha + 1.0) / 2.0)
    return num / num.sum(dim=1, keepdim=True).clamp(min=EPS)


class StudentTClusterHead(nn.Module):
    """K learnable centres in the embedding space."""

    def __init__(self, latent_dim: int, n_clusters: int, alpha: float = ALPHA):
        super().__init__()
        self.n_clusters = int(n_clusters)
        self.alpha = float(alpha)
        self.centroids = nn.Parameter(torch.zeros(self.n_clusters, latent_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return student_t_assignment(z, self.centroids, self.alpha)
