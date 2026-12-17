"""StarDist composite loss: BCE on object probabilities + prob-weighted L1 on radial distances."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StarDistLoss(nn.Module):
    """Standard StarDist loss (Schmidt et al., MICCAI 2018).

    L = BCE(prob_logits, target_prob) + dist_weight * weighted_L1(dist_pred, target_dist)

    Weighting the radial distance L1 error by `target_prob` focuses regression accuracy
    near nucleus centers (where NMS selects candidate polygons) and automatically ignores
    background pixels where `target_prob == 0`.
    """

    def __init__(self, dist_weight: float = 0.2) -> None:
        super().__init__()
        self.dist_weight = dist_weight

    def forward(
        self,
        prob_logits: torch.Tensor,
        dist_pred: torch.Tensor,
        target_prob: torch.Tensor,
        target_dist: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        prob_loss = F.binary_cross_entropy_with_logits(prob_logits, target_prob)

        # Mean L1 across rays, weighted by target_prob
        abs_err = torch.abs(dist_pred - target_dist).mean(dim=1, keepdim=True)
        weight_sum = target_prob.sum()
        if weight_sum > 0:
            dist_loss = (target_prob * abs_err).sum() / (weight_sum + 1e-6)
        else:
            dist_loss = abs_err.sum() * 0.0

        total_loss = prob_loss + self.dist_weight * dist_loss
        stats = {
            "loss": float(total_loss.detach().item()),
            "prob_loss": float(prob_loss.detach().item()),
            "dist_loss": float(dist_loss.detach().item()),
        }
        return total_loss, stats
