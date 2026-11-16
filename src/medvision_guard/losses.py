"""Loss functions for standard and class-imbalanced medical classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .configs import SUPPORTED_LOSSES


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class weighting."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_term = (1.0 - pt).pow(self.gamma)
        loss = focal_term * ce_loss
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            loss = alpha_t * loss
        return loss.mean()


def build_loss(
    loss_name: str,
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> nn.Module:
    """Create training loss function by name ('ce', 'weighted_ce', 'focal')."""
    key = loss_name.lower().strip()
    if key not in SUPPORTED_LOSSES:
        raise ValueError(f"Unsupported loss '{loss_name}'. Choose from: {SUPPORTED_LOSSES}")
    if key == "ce":
        return nn.CrossEntropyLoss()
    if key == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights)
    return FocalLoss(alpha=class_weights, gamma=gamma)
