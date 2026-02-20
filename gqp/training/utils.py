import csv
import math
import os
from typing import Dict

import numpy as np
import torch

from ..deps import HAVE_RICH, console, Table


def sanitize_grads(module: torch.nn.Module, max_val=1e4):
    for p in module.parameters():
        if p.grad is not None:
            torch.nan_to_num_(p.grad, nan=0.0, posinf=max_val, neginf=-max_val)
            p.grad.clamp_(-max_val, max_val)


def sanitize_params(module: torch.nn.Module, max_val=1e6):
    with torch.no_grad():
        for p in module.parameters():
            torch.nan_to_num_(p, nan=0.0, posinf=max_val, neginf=-max_val)
            p.clamp_(-max_val, max_val)


def safe_pos_weight(y_all: np.ndarray) -> float:
    y_flat = y_all.reshape(-1)
    y_flat = y_flat[y_flat >= 0]
    if y_flat.size == 0:
        return 1.0
    pos = float((y_flat == 1).sum())
    neg = float((y_flat == 0).sum())
    if pos <= 0:
        return 1.0
    w = neg / max(pos, 1e-6)
    w = math.sqrt(w)
    return float(min(max(w, 1.0), 100.0))


def epoch_summary_table(epoch, lr, tr_loss, val_metrics: Dict):
    is_reg = any(k in val_metrics for k in ("rmse", "mae", "mse", "r2", "pearson"))
    if not HAVE_RICH:
        if is_reg:
            print(
                f"[epoch {epoch}] lr={lr:.2e}  train_loss={tr_loss:.5f}  "
                f"val_rmse={val_metrics.get('rmse', float('nan')):.6f}  "
                f"val_mae={val_metrics.get('mae', float('nan')):.6f}  "
                f"val_r2={val_metrics.get('r2', float('nan')):.6f}  "
                f"val_pearson={val_metrics.get('pearson', float('nan')):.6f}  "
                f"val_attn_sp={val_metrics.get('attn_sparsity', float('nan')):.4f}"
            )
        else:
            print(
                f"[epoch {epoch}] lr={lr:.2e}  train_loss={tr_loss:.5f}  "
                f"val_acc={val_metrics.get('accuracy', float('nan')):.4f}  "
                f"val_f1={val_metrics.get('f1', float('nan')):.4f}  "
                f"val_bacc={val_metrics.get('balanced_accuracy', float('nan')):.4f}  "
                f"val_auc={val_metrics.get('roc_auc', float('nan')):.4f}  "
                f"val_ap={val_metrics.get('ap', float('nan')):.4f}  "
                f"val_attn_sp={val_metrics.get('attn_sparsity', float('nan')):.4f}"
            )
        return

    table = Table(title=f"Epoch {epoch} Summary", show_header=True)
    if is_reg:
        for col in ["LR", "Train Loss", "Val RMSE", "Val MAE", "Val R2", "Val Pearson", "ValAttnSp"]:
            table.add_column(col, justify="right")
        table.add_row(
            f"{lr:.2e}",
            f"{tr_loss:.5f}",
            f"{val_metrics.get('rmse', float('nan')):.6f}",
            f"{val_metrics.get('mae', float('nan')):.6f}",
            f"{val_metrics.get('r2', float('nan')):.6f}",
            f"{val_metrics.get('pearson', float('nan')):.6f}",
            f"{val_metrics.get('attn_sparsity', float('nan')):.4f}",
        )
    else:
        for col in ["LR", "Train Loss", "Val Acc", "Val F1", "Val BAcc", "Val AUC", "Val AP", "ValAttnSp"]:
            table.add_column(col, justify="right")
        table.add_row(
            f"{lr:.2e}",
            f"{tr_loss:.5f}",
            f"{val_metrics.get('accuracy', float('nan')):.4f}",
            f"{val_metrics.get('f1', float('nan')):.4f}",
            f"{val_metrics.get('balanced_accuracy', float('nan')):.4f}",
            f"{val_metrics.get('roc_auc', float('nan')):.4f}",
            f"{val_metrics.get('ap', float('nan')):.4f}",
            f"{val_metrics.get('attn_sparsity', float('nan')):.4f}",
        )
    console.print(table)


def write_csv_header(path, header):
    is_new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(header)


def write_csv_row(path, row):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


__all__ = [
    "sanitize_grads",
    "sanitize_params",
    "safe_pos_weight",
    "epoch_summary_table",
    "write_csv_header",
    "write_csv_row",
]
