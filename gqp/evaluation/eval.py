import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from ..deps import HAVE_MPL, HAVE_RICH, plt, console, Table
from .metrics import (
    binary_ece,
    pretty_confmat,
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
)
from ..models import End2EndClassifier


@torch.no_grad()
def evaluate_attn_mlp(
    net: End2EndClassifier,
    seqs: List[str],
    y: np.ndarray,
    calib: Optional[Dict] = None,
    device: str = "cpu",
    batch_size: int = 32,
    save_attn_example_path: Optional[str] = None,
    save_attn_example_idx: int = 0,
    save_attn_examples_dir: Optional[str] = None,
    save_attn_examples_indices: Optional[Sequence[int]] = None,
    save_attn_examples_count: int = 0,
) -> Dict[str, Any]:
    y = y.astype(np.int64, copy=False)
    net.to(device)
    net.eval()

    T = float(calib.get("temperature", 1.0)) if calib else 1.0
    tau = float(calib.get("threshold", 0.5)) if calib else 0.5

    all_logits = []
    all_attn = []
    all_tokens: List[List[str]] = []
    all_attn_masks: List[np.ndarray] = []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i + batch_size]
        logits, attn = net(batch)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp_(-30.0, 30.0)
        all_logits.append(logits.detach().cpu())
        all_attn.append(attn.detach().cpu())
        tokens_batch = None
        if hasattr(net, "backbone") and hasattr(net.backbone, "_last_tokens"):
            tokens_batch = getattr(net.backbone, "_last_tokens", None)
        if tokens_batch is not None:
            all_tokens.extend(tokens_batch)
        mask_batch = None
        if hasattr(net, "backbone") and hasattr(net.backbone, "_last_attn_mask"):
            mask_batch = getattr(net.backbone, "_last_attn_mask", None)
        if mask_batch is not None:
            mask_np = mask_batch.detach().cpu().numpy()
            for row in mask_np:
                all_attn_masks.append(row)
    logits_all = torch.cat(all_logits, dim=0)

    max_len = max(attn.size(-1) for attn in all_attn)
    if all(attn.size(-1) == max_len for attn in all_attn):
        attn_all = torch.cat(all_attn, dim=0)
    else:
        padded = []
        for attn in all_attn:
            if attn.size(-1) == max_len:
                padded.append(attn)
            else:
                pad = torch.zeros(attn.size(0), attn.size(1), max_len, dtype=attn.dtype)
                pad[:, :, :attn.size(-1)] = attn
                padded.append(pad)
        attn_all = torch.cat(padded, dim=0)
    attn_all = attn_all.numpy()

    p = torch.sigmoid(logits_all / max(T, 1e-3)).numpy()
    if p.ndim == 1:
        p = p[:, None]
    y_np = y
    if y_np.ndim == 1:
        y_np = y_np[:, None]
    mask = y_np >= 0
    if not np.any(mask):
        y_true_flat = np.array([], dtype=int)
        p_flat = np.array([], dtype=float)
    else:
        y_true_flat = y_np[mask].astype(int)
        p_flat = p[mask]

    y_pred_flat = (p_flat >= tau).astype(int)

    if y_true_flat.size == 0:
        cm = np.zeros((2, 2), dtype=int)
        acc = f1 = bacc = auc = ap = mcc = avg_conf = ece = float("nan")
    else:
        cm = confusion_matrix(y_true_flat, y_pred_flat, labels=[0, 1])
        acc = accuracy_score(y_true_flat, y_pred_flat)
        f1 = f1_score(y_true_flat, y_pred_flat)
        bacc = balanced_accuracy_score(y_true_flat, y_pred_flat)
        avg_conf = float(np.mean(np.maximum(p_flat, 1 - p_flat)))
        ece = binary_ece(p_flat, y_true_flat)
        try:
            auc = roc_auc_score(y_true_flat, p_flat)
        except Exception:
            auc = float("nan")
        try:
            ap = average_precision_score(y_true_flat, p_flat)
        except Exception:
            ap = float("nan")
        try:
            mcc = matthews_corrcoef(y_true_flat, y_pred_flat)
        except Exception:
            mcc = float("nan")

    metrics: Dict[str, Any] = {
        "n": int(len(y_true_flat)),
        "accuracy": float(acc),
        "f1": float(f1),
        "balanced_accuracy": float(bacc),
        "mcc": float(mcc),
        "avg_confidence": float(avg_conf),
        "ece": float(ece),
        "roc_auc": float(auc),
        "ap": float(ap),
        "auroc": float(auc),
        "pr_auc": float(ap),
        "raw_logits": logits_all.numpy(),
        "confmat": cm,
        "attn": attn_all,
    }

    per_task_metrics: Optional[List[Dict[str, Any]]] = None
    if y_np.shape[1] > 1:
        T_tasks = y_np.shape[1]
        cfg = getattr(net, "cfg", None)
        names = None
        if cfg is not None and getattr(cfg, "task_names", None):
            names = list(cfg.task_names)
        if names is None:
            names = [f"task{i}" for i in range(T_tasks)]
        if len(names) < T_tasks:
            names = names + [f"task{i}" for i in range(len(names), T_tasks)]
        names = names[:T_tasks]

        per_task_metrics = []
        for t in range(T_tasks):
            mt = y_np[:, t] >= 0
            if not np.any(mt):
                m_t = {
                    "task": names[t],
                    "n": 0,
                    "accuracy": float("nan"),
                    "f1": float("nan"),
                    "balanced_accuracy": float("nan"),
                    "mcc": float("nan"),
                    "roc_auc": float("nan"),
                    "ap": float("nan"),
                    "auroc": float("nan"),
                    "pr_auc": float("nan"),
                }
            else:
                y_t = y_np[mt, t].astype(int)
                p_t = p[mt, t]
                pred_t = (p_t >= tau).astype(int)
                acc_t = accuracy_score(y_t, pred_t)
                f1_t = f1_score(y_t, pred_t)
                bacc_t = balanced_accuracy_score(y_t, pred_t)
                try:
                    mcc_t = matthews_corrcoef(y_t, pred_t)
                except Exception:
                    mcc_t = float("nan")
                try:
                    auc_t = roc_auc_score(y_t, p_t)
                except Exception:
                    auc_t = float("nan")
                try:
                    ap_t = average_precision_score(y_t, p_t)
                except Exception:
                    ap_t = float("nan")
                m_t = {
                    "task": names[t],
                    "n": int(y_t.shape[0]),
                    "accuracy": float(acc_t),
                    "f1": float(f1_t),
                    "balanced_accuracy": float(bacc_t),
                    "mcc": float(mcc_t),
                    "roc_auc": float(auc_t),
                    "ap": float(ap_t),
                    "auroc": float(auc_t),
                    "pr_auc": float(ap_t),
                }
            per_task_metrics.append(m_t)
        metrics["per_task"] = per_task_metrics

    if HAVE_RICH and console is not None:
        table = Table(title="Evaluation")
        for col in ["N", "Acc", "F1", "BAcc", "MCC", "AUROC", "PR-AUC", "AvgConf", "ECE", "Thresh"]:
            table.add_column(col, justify="right")
        table.add_row(
            str(metrics["n"]),
            f"{metrics['accuracy']:.4f}", f"{metrics['f1']:.4f}",
            f"{metrics['balanced_accuracy']:.4f}", f"{metrics['mcc']:.4f}",
            f"{metrics['auroc']:.4f}", f"{metrics['pr_auc']:.4f}", f"{metrics['avg_confidence']:.4f}",
            f"{metrics['ece']:.4f}", f"{tau:.2f}"
        )
        console.print(table)
        console.print(pretty_confmat(cm))

        if per_task_metrics is not None:
            ttable = Table(title="Per-task Evaluation", show_header=True)
            for col in ["Task", "N", "Acc", "F1", "BAcc", "MCC", "AUROC", "PR-AUC"]:
                ttable.add_column(col, justify="right")
            for m_t in per_task_metrics:
                ttable.add_row(
                    m_t["task"],
                    str(m_t["n"]),
                    f"{m_t['accuracy']:.4f}",
                    f"{m_t['f1']:.4f}",
                    f"{m_t['balanced_accuracy']:.4f}",
                    f"{m_t['mcc']:.4f}",
                    f"{m_t['auroc']:.4f}",
                    f"{m_t['pr_auc']:.4f}",
                )
            console.print(ttable)
    else:
        print(
            f"[EVAL] n={metrics['n']} acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
            f"bacc={metrics['balanced_accuracy']:.4f} mcc={metrics['mcc']:.4f} "
            f"auroc={metrics['auroc']:.4f} pr_auc={metrics['pr_auc']:.4f} "
            f"conf={metrics['avg_confidence']:.4f} ece={metrics['ece']:.4f}"
        )
        print(pretty_confmat(cm))
        if per_task_metrics is not None:
            print("Per-task evaluation:")
            for m_t in per_task_metrics:
                print(
                    f"  [{m_t['task']}] n={m_t['n']} "
                    f"acc={m_t['accuracy']:.4f} f1={m_t['f1']:.4f} "
                    f"bacc={m_t['balanced_accuracy']:.4f} mcc={m_t['mcc']:.4f} "
                    f"auroc={m_t['auroc']:.4f} pr_auc={m_t['pr_auc']:.4f}"
                )
    # Optionally save a token-level attention heatmap for one sample (for quick qualitative checks)
    def _save_attn(attn_ex: np.ndarray, labels: Sequence[str], path: str, mask_ex: Optional[np.ndarray] = None):
        if attn_ex.ndim == 1:
            attn_mat = attn_ex[None, :]
        else:
            attn_mat = attn_ex
        if mask_ex is not None:
            # use mask to cut off padding; keep special tokens where mask==1
            mask_ex = mask_ex[: attn_mat.shape[-1]]
            valid_len = int(mask_ex.sum())
        else:
            valid_len = attn_mat.shape[-1]
        L = min(len(labels), valid_len)
        attn_mat = attn_mat[:, :L]
        labels = list(labels[:L])

        fig = plt.figure(figsize=(max(6, L / 10), 2.5))
        plt.imshow(attn_mat, aspect="auto", cmap="viridis")
        plt.yticks([])
        plt.xticks(range(L), labels, rotation=90, fontsize=6)
        plt.colorbar(label="attention")
        plt.tight_layout()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        plt.savefig(path, dpi=200)
        plt.close(fig)

    if (not HAVE_MPL) or (plt is None):
        print("[viz] matplotlib not available; skip attention heatmap.")
    else:
        if save_attn_example_path is not None and len(seqs) > 0 and attn_all.size > 0:
            idx = max(0, min(len(seqs) - 1, int(save_attn_example_idx)))
            try:
                labels = all_tokens[idx] if all_tokens else list(seqs[idx])
                mask_ex = None
                if all_attn_masks and idx < len(all_attn_masks):
                    mask_ex = all_attn_masks[idx]
                _save_attn(attn_all[idx], labels, save_attn_example_path, mask_ex)
                metrics["attn_example_path"] = save_attn_example_path
                print(f"[viz] attention heatmap -> {save_attn_example_path}")
            except Exception as e:
                print(f"[viz] failed to save attention heatmap: {e}")

        if save_attn_examples_dir and len(seqs) > 0 and attn_all.size > 0:
            indices: List[int]
            if save_attn_examples_indices is not None:
                indices = [int(i) for i in save_attn_examples_indices]
            else:
                count = max(0, int(save_attn_examples_count))
                indices = list(range(min(count, len(seqs))))
            if indices:
                os.makedirs(save_attn_examples_dir, exist_ok=True)
                saved_paths: List[str] = []
                for idx in indices:
                    if idx < 0 or idx >= len(seqs):
                        continue
                    path = os.path.join(save_attn_examples_dir, f"attn_{idx}.png")
                    try:
                        labels = all_tokens[idx] if all_tokens else list(seqs[idx])
                        mask_ex = None
                        if all_attn_masks and idx < len(all_attn_masks):
                            mask_ex = all_attn_masks[idx]
                        _save_attn(attn_all[idx], labels, path, mask_ex)
                        saved_paths.append(path)
                    except Exception as e:
                        print(f"[viz] failed to save attention heatmap for idx {idx}: {e}")
                if saved_paths:
                    metrics["attn_examples_dir"] = save_attn_examples_dir
                    metrics["attn_examples_saved"] = saved_paths
                    print(f"[viz] attention heatmaps -> {', '.join(saved_paths)}")
    return metrics


@torch.no_grad()
def evaluate_attn_mlp_regression(
    net: End2EndClassifier,
    seqs: List[str],
    y: np.ndarray,
    device: str = "cpu",
    batch_size: int = 32,
    save_attn_example_path: Optional[str] = None,
    save_attn_example_idx: int = 0,
    save_attn_examples_dir: Optional[str] = None,
    save_attn_examples_indices: Optional[Sequence[int]] = None,
    save_attn_examples_count: int = 0,
) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.float32)
    net.to(device)
    net.eval()

    all_logits = []
    all_attn = []
    all_tokens: List[List[str]] = []
    all_attn_masks: List[np.ndarray] = []
    for i in range(0, len(seqs), batch_size):
        batch = seqs[i:i + batch_size]
        logits, attn = net(batch)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e6, neginf=-1e6).clamp_(-1e6, 1e6)
        all_logits.append(logits.detach().cpu())
        all_attn.append(attn.detach().cpu())
        tokens_batch = None
        if hasattr(net, "backbone") and hasattr(net.backbone, "_last_tokens"):
            tokens_batch = getattr(net.backbone, "_last_tokens", None)
        if tokens_batch is not None:
            all_tokens.extend(tokens_batch)
        mask_batch = None
        if hasattr(net, "backbone") and hasattr(net.backbone, "_last_attn_mask"):
            mask_batch = getattr(net.backbone, "_last_attn_mask", None)
        if mask_batch is not None:
            mask_np = mask_batch.detach().cpu().numpy()
            for row in mask_np:
                all_attn_masks.append(row)

    logits_all = torch.cat(all_logits, dim=0)
    preds = logits_all.numpy()
    if preds.ndim == 1:
        preds = preds[:, None]

    max_len = max(attn.size(-1) for attn in all_attn)
    if all(attn.size(-1) == max_len for attn in all_attn):
        attn_all = torch.cat(all_attn, dim=0)
    else:
        padded = []
        for attn in all_attn:
            if attn.size(-1) == max_len:
                padded.append(attn)
            else:
                pad = torch.zeros(attn.size(0), attn.size(1), max_len, dtype=attn.dtype)
                pad[:, :, :attn.size(-1)] = attn
                padded.append(pad)
        attn_all = torch.cat(padded, dim=0)
    attn_all = attn_all.numpy()

    y_np = y
    if y_np.ndim == 1:
        y_np = y_np[:, None]
    if y_np.shape[1] != preds.shape[1] and preds.shape[1] == 1:
        preds = np.broadcast_to(preds, (preds.shape[0], y_np.shape[1]))

    mask = np.isfinite(y_np)
    if not np.any(mask):
        y_true_flat = np.array([], dtype=np.float32)
        y_pred_flat = np.array([], dtype=np.float32)
    else:
        y_true_flat = y_np[mask].astype(np.float32)
        y_pred_flat = preds[mask].astype(np.float32)

    def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_true.size < 2:
            return float("nan")
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
        if not (np.isfinite(ss_tot) and ss_tot > 0):
            return float("nan")
        return float(1.0 - ss_res / ss_tot)

    def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_true.size < 2:
            return float("nan")
        yt = y_true.astype(float)
        yp = y_pred.astype(float)
        if float(np.std(yt)) <= 0 or float(np.std(yp)) <= 0:
            return float("nan")
        c = np.corrcoef(yt, yp)
        return float(c[0, 1])

    if y_true_flat.size == 0:
        mse = rmse = mae = r2 = pearson = float("nan")
    else:
        err = (y_pred_flat - y_true_flat).astype(np.float64)
        mse = float(np.mean(err**2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(err)))
        r2 = _safe_r2(y_true_flat, y_pred_flat)
        pearson = _safe_pearson(y_true_flat, y_pred_flat)

    metrics: Dict[str, Any] = {
        "n": int(y_true_flat.size),
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "pearson": float(pearson),
        "preds": preds,
        "attn": attn_all,
    }

    per_task_metrics: Optional[List[Dict[str, Any]]] = None
    if y_np.shape[1] > 1:
        T_tasks = y_np.shape[1]
        cfg = getattr(net, "cfg", None)
        names = None
        if cfg is not None and getattr(cfg, "task_names", None):
            names = list(cfg.task_names)
        if names is None:
            names = [f"task{i}" for i in range(T_tasks)]
        if len(names) < T_tasks:
            names = names + [f"task{i}" for i in range(len(names), T_tasks)]
        names = names[:T_tasks]

        per_task_metrics = []
        for t in range(T_tasks):
            mt = np.isfinite(y_np[:, t])
            if not np.any(mt):
                m_t = {"task": names[t], "n": 0, "mse": float("nan"), "rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "pearson": float("nan")}
            else:
                yt = y_np[mt, t].astype(np.float32)
                yp = preds[mt, t].astype(np.float32)
                err = (yp - yt).astype(np.float64)
                mse_t = float(np.mean(err**2))
                m_t = {
                    "task": names[t],
                    "n": int(yt.shape[0]),
                    "mse": float(mse_t),
                    "rmse": float(np.sqrt(mse_t)),
                    "mae": float(np.mean(np.abs(err))),
                    "r2": _safe_r2(yt, yp),
                    "pearson": _safe_pearson(yt, yp),
                }
            per_task_metrics.append(m_t)
        metrics["per_task"] = per_task_metrics

    if HAVE_RICH and console is not None:
        table = Table(title="Regression Evaluation")
        for col in ["N", "RMSE", "MAE", "R2", "Pearson"]:
            table.add_column(col, justify="right")
        table.add_row(
            str(metrics["n"]),
            f"{metrics['rmse']:.6f}",
            f"{metrics['mae']:.6f}",
            f"{metrics['r2']:.6f}",
            f"{metrics['pearson']:.6f}",
        )
        console.print(table)
        if per_task_metrics is not None:
            ttable = Table(title="Per-task Regression", show_header=True)
            for col in ["Task", "N", "RMSE", "MAE", "R2", "Pearson"]:
                ttable.add_column(col, justify="right")
            for m_t in per_task_metrics:
                ttable.add_row(
                    m_t["task"],
                    str(m_t["n"]),
                    f"{m_t['rmse']:.6f}",
                    f"{m_t['mae']:.6f}",
                    f"{m_t['r2']:.6f}",
                    f"{m_t['pearson']:.6f}",
                )
            console.print(ttable)
    else:
        print(
            f"[EVAL/reg] n={metrics['n']} rmse={metrics['rmse']:.6f} mae={metrics['mae']:.6f} "
            f"r2={metrics['r2']:.6f} pearson={metrics['pearson']:.6f}"
        )

    # Optional attention heatmaps (same style as classification)
    def _save_attn(attn_ex: np.ndarray, labels: Sequence[str], path: str, mask_ex: Optional[np.ndarray] = None):
        if attn_ex.ndim == 1:
            attn_mat = attn_ex[None, :]
        else:
            attn_mat = attn_ex
        if mask_ex is not None:
            mask_ex = mask_ex[: attn_mat.shape[-1]]
            valid_len = int(mask_ex.sum())
        else:
            valid_len = attn_mat.shape[-1]
        L = min(len(labels), valid_len)
        attn_mat = attn_mat[:, :L]
        labels = list(labels[:L])

        fig = plt.figure(figsize=(max(6, L / 10), 2.5))
        plt.imshow(attn_mat, aspect="auto", cmap="viridis")
        plt.yticks([])
        plt.xticks(range(L), labels, rotation=90, fontsize=6)
        plt.colorbar(label="attention")
        plt.tight_layout()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        plt.savefig(path, dpi=200)
        plt.close(fig)

    if (not HAVE_MPL) or (plt is None):
        return metrics

    if save_attn_example_path is not None and len(seqs) > 0 and attn_all.size > 0:
        idx = max(0, min(len(seqs) - 1, int(save_attn_example_idx)))
        try:
            labels = all_tokens[idx] if all_tokens else list(seqs[idx])
            mask_ex = all_attn_masks[idx] if (all_attn_masks and idx < len(all_attn_masks)) else None
            _save_attn(attn_all[idx], labels, save_attn_example_path, mask_ex)
            metrics["attn_example_path"] = save_attn_example_path
            print(f"[viz] attention heatmap -> {save_attn_example_path}")
        except Exception as e:
            print(f"[viz] failed to save attention heatmap: {e}")

    if save_attn_examples_dir and len(seqs) > 0 and attn_all.size > 0:
        indices: List[int]
        if save_attn_examples_indices is not None:
            indices = [int(i) for i in save_attn_examples_indices]
        else:
            count = max(0, int(save_attn_examples_count))
            indices = list(range(min(count, len(seqs))))
        if indices:
            os.makedirs(save_attn_examples_dir, exist_ok=True)
            saved_paths: List[str] = []
            for idx in indices:
                if idx < 0 or idx >= len(seqs):
                    continue
                path = os.path.join(save_attn_examples_dir, f"attn_{idx}.png")
                try:
                    labels = all_tokens[idx] if all_tokens else list(seqs[idx])
                    mask_ex = all_attn_masks[idx] if (all_attn_masks and idx < len(all_attn_masks)) else None
                    _save_attn(attn_all[idx], labels, path, mask_ex)
                    saved_paths.append(path)
                except Exception as e:
                    print(f"[viz] failed to save attention heatmap for idx {idx}: {e}")
            if saved_paths:
                metrics["attn_examples_dir"] = save_attn_examples_dir
                metrics["attn_examples_saved"] = saved_paths
                print(f"[viz] attention heatmaps -> {', '.join(saved_paths)}")

    return metrics


__all__ = ["evaluate_attn_mlp", "evaluate_attn_mlp_regression"]
