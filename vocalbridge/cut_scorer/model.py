from __future__ import annotations

import torch
from torch import nn


class CutScoreNet(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def pairwise_logistic_loss(scores: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
    high_idx, low_idx = torch.where(quality[:, None] > quality[None, :] + 1e-6)
    if high_idx.numel() == 0:
        return scores.sum() * 0.0
    diffs = scores[high_idx] - scores[low_idx]
    weights = torch.ones_like(diffs)
    exact_vs_jitter = (quality[high_idx] >= 0.99) & (quality[low_idx] > 0.0)
    weights = torch.where(exact_vs_jitter, weights * 80.0, weights)
    losses = -torch.nn.functional.logsigmoid(diffs)
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)
