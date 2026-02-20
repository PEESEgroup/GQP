import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    confusion_matrix, roc_auc_score, average_precision_score, matthews_corrcoef
)


def fit_temperature_and_threshold(logits: torch.Tensor, y_true: np.ndarray,
                                  metric: str = "accuracy") -> Tuple[float, float]:
    logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp_(-30.0, 30.0)
    y = torch.tensor(y_true, dtype=torch.float32, device=logits.device)
    T = torch.nn.Parameter(torch.tensor(1.0, device=logits.device))
    opt = torch.optim.LBFGS([T], max_iter=50)

    p0 = torch.sigmoid(logits).detach().cpu().numpy()
    bacc0 = balanced_accuracy_score(y_true, (p0 >= 0.5).astype(int))
    if abs(bacc0 - 0.5) < 1e-3:
        return 1.0, 0.5

    def closure():
        opt.zero_grad()
        p = torch.sigmoid(logits / torch.clamp(T, min=1e-3))
        loss = -(y * torch.log(p + 1e-9) + (1 - y) * torch.log(1 - p + 1e-9)).mean()
        loss.backward()
        return loss

    opt.step(closure)
    T_star = float(T.detach().cpu().item())

    p = torch.sigmoid(logits / max(T_star, 1e-3)).detach().cpu().numpy()
    grid = np.linspace(0.0, 1.0, 401)
    best_tau, best_score = 0.5, -1.0
    for tau in grid:
        pred = (p >= tau).astype(int)
        if metric == "f1":
            s = f1_score(y_true, pred)
        elif metric in ("balanced_accuracy", "bacc", "balanced-accuracy"):
            s = balanced_accuracy_score(y_true, pred)
        else:
            s = accuracy_score(y_true, pred)
        if s > best_score:
            best_score, best_tau = s, float(tau)
    return T_star, best_tau


def binary_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(probs, bins) - 1
    ece, n = 0.0, len(y_true)
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        acc_b = np.mean((probs[mask] >= 0.5) == (y_true[mask] == 1))
        conf_b = np.mean(probs[mask])
        ece += np.abs(acc_b - conf_b) * (np.sum(mask) / n)
    return float(ece)


def pretty_confmat(cm: np.ndarray) -> str:
    return (
        f"Confusion Matrix\n"
        f"  TN={cm[0,0]:5d}  FP={cm[0,1]:5d}\n"
        f"  FN={cm[1,0]:5d}  TP={cm[1,1]:5d}"
    )


def attn_sparsity_from_entropy(attn: torch.Tensor) -> float:
    """
    Sparsity approximation: 1 - H(p)/log(L)
    """
    if attn.dim() == 4:
        a = attn.mean(dim=(1, 2))  # (B, L)
    elif attn.dim() == 3:
        a = attn.mean(dim=1)       # (B, L)
    else:
        a = attn
    a = a.clamp(min=1e-9)
    a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    H = -(a * a.log()).sum(dim=-1)
    L = a.size(-1)
    if L <= 1:
        return 0.0
    H_uniform = math.log(L)
    sparsity = 1.0 - (H / max(H_uniform, 1e-8))
    return float(sparsity.mean().item())


__all__ = [
    "fit_temperature_and_threshold",
    "binary_ece",
    "pretty_confmat",
    "attn_sparsity_from_entropy",
    "accuracy_score",
    "f1_score",
    "balanced_accuracy_score",
    "roc_auc_score",
    "average_precision_score",
    "matthews_corrcoef",
    "confusion_matrix",
]
