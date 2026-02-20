from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_balanced_weight(y: np.ndarray, beta: float = 0.9999) -> Tuple[float, float]:
    y_flat = y.reshape(-1)
    y_flat = y_flat[y_flat >= 0]
    if y_flat.size == 0:
        return 0.5, 0.5
    n_pos = float((y_flat == 1).sum())
    n_neg = float((y_flat == 0).sum())

    def eff_num(n): return (1.0 - beta**n) / (1.0 - beta) if n > 0 else 0.0

    w_pos = 1.0 / max(eff_num(n_pos), 1.0e-9)
    w_neg = 1.0 / max(eff_num(n_neg), 1.0e-9)
    Z = w_pos + w_neg
    return float(w_pos / Z), float(w_neg / Z)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        p = torch.sigmoid(logits.clamp(-30, 30))
        targets = targets.float()
        pt = p * targets + (1 - p) * (1 - targets)
        w = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = -w * (1 - pt).pow(self.gamma) * torch.log(pt + 1e-9)
        return loss.mean() if self.reduction == "mean" else loss.sum()


def masked_bce_with_logits(logits: torch.Tensor,
                           targets: torch.Tensor,
                           pos_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    device = logits.device
    if targets.ndim == 1:
        mask = targets >= 0
    else:
        mask = targets >= 0
    if not mask.any():
        return torch.zeros([], device=device)
    if logits.ndim == 1 and targets.ndim > 1:
        logits = logits.unsqueeze(-1)
    logits_sel = logits[mask]
    targets_sel = targets[mask].float()
    if pos_weight is not None:
        pw = pos_weight.to(device)
        loss = F.binary_cross_entropy_with_logits(
            logits_sel, targets_sel, pos_weight=pw, reduction="mean"
        )
    else:
        loss = F.binary_cross_entropy_with_logits(
            logits_sel, targets_sel, reduction="mean"
        )
    return loss


def flatten_valid_for_focal(logits: torch.Tensor,
                            targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if targets.ndim == 1:
        mask = targets >= 0
        if logits.ndim == 1:
            logits_sel = logits[mask]
        else:
            logits_sel = logits[:, 0][mask]
        targets_sel = targets[mask].float()
    else:
        mask = targets >= 0
        if logits.ndim == 1:
            logits = logits.unsqueeze(-1)
        logits_sel = logits[mask]
        targets_sel = targets[mask].float()
    return logits_sel.view(-1), targets_sel.view(-1)


def masked_mse(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    device = logits.device
    if logits.ndim == 1 and targets.ndim > 1:
        logits = logits.unsqueeze(-1)
    mask = torch.isfinite(targets)
    if not bool(mask.any()):
        return torch.zeros([], device=device)
    return F.mse_loss(logits[mask], targets[mask], reduction="mean")


def masked_mae(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    device = logits.device
    if logits.ndim == 1 and targets.ndim > 1:
        logits = logits.unsqueeze(-1)
    mask = torch.isfinite(targets)
    if not bool(mask.any()):
        return torch.zeros([], device=device)
    return F.l1_loss(logits[mask], targets[mask], reduction="mean")


def masked_huber(logits: torch.Tensor, targets: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    device = logits.device
    if logits.ndim == 1 and targets.ndim > 1:
        logits = logits.unsqueeze(-1)
    mask = torch.isfinite(targets)
    if not bool(mask.any()):
        return torch.zeros([], device=device)
    return F.smooth_l1_loss(logits[mask], targets[mask], reduction="mean", beta=float(delta))


__all__ = [
    "FocalLoss",
    "masked_bce_with_logits",
    "flatten_valid_for_focal",
    "masked_mse",
    "masked_mae",
    "masked_huber",
    "class_balanced_weight",
]
