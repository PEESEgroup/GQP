#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Search deletion strategies to maximize performance drop when deleting
attention-important residues.

Compares multiple deletion strategies on latest GQP models:
- high-attn variants (mean/max/union/window)
- low-attn control
- random control

Reports drops in Accuracy/F1/AUROC versus baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    import matplotlib.pyplot as plt  # type: ignore

    HAVE_MPL = True
    plt.switch_backend("Agg")
except Exception:
    HAVE_MPL = False
    plt = None

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gqp import load_checkpoint, load_jsonl_sequences, resolve_device
from gqp.config import TrainConfig
from gqp.models import End2EndClassifier
from gqp.evaluation.metrics import accuracy_score, f1_score, roc_auc_score


@dataclass
class TaskSpec:
    name: str
    model_dir: str
    jsonl: str


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _load_checkpoint_compat(path: str, prefer_best: bool) -> Tuple[torch.nn.Module, TrainConfig]:
    try:
        net, cfg, _ = load_checkpoint(path, prefer_best=prefer_best)
        return net, cfg
    except RuntimeError as e:
        if "Error(s) in loading state_dict" not in str(e):
            raise
        cfg_path = os.path.join(path, "train_cfg.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        cfg = TrainConfig(**d)
        device = resolve_device(cfg.device)
        cfg.device = str(device)
        net = End2EndClassifier(cfg, device)
        ckpt_path = os.path.join(path, "gqp_model_best.pt" if prefer_best else "gqp_model.pt")
        if not os.path.isfile(ckpt_path):
            ckpt_path = os.path.join(path, "gqp_model.pt")
        sd = torch.load(ckpt_path, map_location="cpu")
        missing = net.load_state_dict(sd, strict=False)
        print(
            f"[search] WARN strict load failed; fallback strict=False. "
            f"missing={len(missing.missing_keys)} unexpected={len(missing.unexpected_keys)}"
        )
        net.to(device)
        return net, cfg


def _discover_tasks(models_root: str, data_root: str) -> List[TaskSpec]:
    out: List[TaskSpec] = []
    for name in sorted(os.listdir(models_root)):
        d = os.path.join(models_root, name)
        if not (os.path.isdir(d) and name.endswith("_retrain")):
            continue
        task = name[: -len("_retrain")]
        ck_best = os.path.join(d, "gqp_model_best.pt")
        ck_last = os.path.join(d, "gqp_model.pt")
        if not (os.path.isfile(ck_best) or os.path.isfile(ck_last)):
            continue
        j = os.path.join(data_root, task, "val.jsonl")
        if not os.path.isfile(j):
            continue
        out.append(TaskSpec(task, d, j))
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _infer_logits_attn(net: torch.nn.Module, seqs: Sequence[str], batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    all_logits: List[np.ndarray] = []
    all_attn: List[np.ndarray] = []
    all_mask: List[np.ndarray] = []
    all_spec: List[np.ndarray] = []

    with torch.inference_mode():
        for i in range(0, len(seqs), batch_size):
            batch = list(seqs[i : i + batch_size])
            logits_t, attn_t = net(batch)
            logits_t = torch.nan_to_num(logits_t, nan=0.0, posinf=30.0, neginf=-30.0).clamp_(-30.0, 30.0)
            if logits_t.ndim == 1:
                logits_t = logits_t.unsqueeze(-1)
            all_logits.append(logits_t.detach().cpu().float().numpy())
            all_attn.append(attn_t.detach().cpu().float().numpy())

            m = getattr(getattr(net, "backbone", None), "_last_attn_mask", None)
            s = getattr(getattr(net, "backbone", None), "_last_spec_mask", None)
            if m is None or s is None:
                raise RuntimeError("Missing _last_attn_mask/_last_spec_mask")
            all_mask.append(m.detach().cpu().numpy())
            all_spec.append(s.detach().cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)

    max_len = max(a.shape[-1] for a in all_attn)
    attn_pad = []
    for a in all_attn:
        if a.shape[-1] == max_len:
            attn_pad.append(a)
        else:
            y = np.zeros((a.shape[0], a.shape[1], max_len), dtype=a.dtype)
            y[:, :, : a.shape[-1]] = a
            attn_pad.append(y)
    attn = np.concatenate(attn_pad, axis=0)

    max_m = max(m.shape[-1] for m in all_mask)
    mask = np.zeros((len(seqs), max_m), dtype=np.int64)
    spec = np.ones((len(seqs), max_m), dtype=np.int64)
    r = 0
    for m, s in zip(all_mask, all_spec):
        b, L = m.shape
        mask[r : r + b, :L] = m
        spec[r : r + b, :L] = s
        r += b

    return logits, attn, mask, spec


def _infer_logits_only(net: torch.nn.Module, seqs: Sequence[str], batch_size: int) -> np.ndarray:
    outs: List[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(seqs), batch_size):
            batch = list(seqs[i : i + batch_size])
            logits_t, _ = net(batch)
            logits_t = torch.nan_to_num(logits_t, nan=0.0, posinf=30.0, neginf=-30.0).clamp_(-30.0, 30.0)
            if logits_t.ndim == 1:
                logits_t = logits_t.unsqueeze(-1)
            outs.append(logits_t.detach().cpu().float().numpy())
    if not outs:
        return np.zeros((0, 1), dtype=np.float32)
    return np.concatenate(outs, axis=0)


def _valid_token_attn(attn_ex: np.ndarray, attn_mask_ex: np.ndarray, spec_mask_ex: np.ndarray, seq_len: int) -> np.ndarray:
    a = np.asarray(attn_ex)
    if a.ndim == 1:
        a = a[None, :]
    L = a.shape[-1]
    m = np.asarray(attn_mask_ex).astype(bool, copy=False)[:L]
    s = np.asarray(spec_mask_ex).astype(np.int64, copy=False)[:L]
    keep = m & (s == 0)
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        # fallback pseudo-attn (uniform)
        n = max(1, seq_len)
        return np.full((1, n), 1.0 / n, dtype=np.float64)

    a2 = a[:, idx]
    n = min(seq_len, a2.shape[-1])
    if n <= 0:
        return np.full((1, 1), 1.0, dtype=np.float64)
    a2 = a2[:, :n]
    a2 = np.nan_to_num(a2, nan=0.0, posinf=0.0, neginf=0.0)
    row_sum = a2.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 0] = 1.0
    a2 = a2 / row_sum
    return a2


def _delete_positions(seq: str, pos: Sequence[int]) -> str:
    if len(seq) <= 1:
        return seq
    keep = np.ones((len(seq),), dtype=bool)
    for p in pos:
        if 0 <= int(p) < len(seq):
            keep[int(p)] = False
    out = [seq[i] for i in range(len(seq)) if keep[i]]
    if not out:
        return seq[0]
    return "".join(out)


def _top_window_positions(score: np.ndarray, k: int) -> np.ndarray:
    n = score.size
    if n <= 1:
        return np.array([], dtype=int)
    k = max(1, min(k, n - 1))
    pref = np.zeros((n + 1,), dtype=np.float64)
    pref[1:] = np.cumsum(score)
    best_s = -1e18
    best_i = 0
    for i in range(0, n - k + 1):
        s = pref[i + k] - pref[i]
        if s > best_s:
            best_s = s
            best_i = i
    return np.arange(best_i, best_i + k, dtype=int)


def _pick_positions(attn_mat: np.ndarray, strategy: str, k: int, rng: np.random.Generator) -> np.ndarray:
    P, L = attn_mat.shape
    k = max(1, min(k, L - 1))
    mean_s = attn_mat.mean(axis=0)
    max_s = attn_mat.max(axis=0)

    if strategy == "high_mean_topk":
        return np.argsort(-mean_s)[:k]
    if strategy == "high_max_topk":
        return np.argsort(-max_s)[:k]
    if strategy == "high_union_prompt_topk":
        p_each = max(1, int(np.ceil(k / max(P, 1))))
        idx = []
        for p in range(P):
            idx.extend(np.argsort(-attn_mat[p])[:p_each].tolist())
        uniq = np.array(sorted(set(idx)), dtype=int)
        if uniq.size >= k:
            ord2 = np.argsort(-mean_s[uniq])
            return uniq[ord2[:k]]
        rem = np.setdiff1d(np.argsort(-mean_s), uniq, assume_unique=False)
        add = rem[: max(0, k - uniq.size)]
        return np.concatenate([uniq, add])
    if strategy == "high_mean_window":
        return _top_window_positions(mean_s, k)
    if strategy == "low_mean_topk":
        return np.argsort(mean_s)[:k]
    if strategy == "random":
        return np.sort(rng.choice(L, size=k, replace=False))

    raise ValueError(f"Unknown strategy: {strategy}")


def _eval_metrics(y_true: np.ndarray, logits: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y_true).astype(int).reshape(-1)
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    p = _sigmoid(z)
    pred = (p >= threshold).astype(int)
    out = {
        "acc": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
    }
    try:
        out["auroc"] = float(roc_auc_score(y, p))
    except Exception:
        out["auroc"] = float("nan")
    return out


def _plot_heatmap(rows: List[Dict[str, object]], metric_key: str, out_path: str) -> None:
    if not HAVE_MPL or plt is None or not rows:
        return

    tasks = sorted(set(r["task"] for r in rows))
    strategies = sorted(set(r["strategy"] for r in rows if str(r["subset"]) == "all"))
    if not tasks or not strategies:
        return

    mat = np.full((len(tasks), len(strategies)), np.nan, dtype=np.float64)
    for r in rows:
        if str(r["subset"]) != "all":
            continue
        t = tasks.index(str(r["task"]))
        s = strategies.index(str(r["strategy"]))
        mat[t, s] = float(r.get(metric_key, np.nan))

    fig, ax = plt.subplots(1, 1, figsize=(1.0 + 1.2 * len(strategies), 2.2 + 0.6 * len(tasks)))
    im = ax.imshow(mat, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(np.arange(len(strategies)), strategies, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(tasks)), tasks)
    ax.set_title(metric_key)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def run_task(
    spec: TaskSpec,
    fractions: Sequence[float],
    strategies: Sequence[str],
    random_repeats: int,
    max_samples: int,
    sample_mode: str,
    batch_size: int,
    device_override: Optional[str],
    seed: int,
) -> List[Dict[str, object]]:
    rng = np.random.default_rng(seed)
    net, cfg = _load_checkpoint_compat(spec.model_dir, prefer_best=True)
    if device_override:
        cfg.device = device_override
    device = resolve_device(cfg.device)
    net.to(device)
    net.eval()

    seqs, y = load_jsonl_sequences(spec.jsonl)
    y = np.asarray(y).astype(int)

    if max_samples > 0 and len(seqs) > max_samples:
        if sample_mode == "random":
            idx = np.sort(rng.choice(len(seqs), size=max_samples, replace=False))
        else:
            idx = np.arange(max_samples)
        seqs = [seqs[int(i)] for i in idx]
        y = y[idx]

    base_logits, base_attn, base_mask, base_spec = _infer_logits_attn(net, seqs, batch_size=batch_size)
    if base_logits.shape[1] != 1:
        raise ValueError(f"Only binary task supported. got {base_logits.shape}")

    base_z = base_logits[:, 0]
    base_pred = (_sigmoid(base_z) >= 0.5).astype(int)
    correct_mask = base_pred == y

    rows: List[Dict[str, object]] = []

    for frac in fractions:
        for strategy in strategies:
            acc_rep = []
            f1_rep = []
            auc_rep = []

            reps = random_repeats if strategy == "random" else 1
            for rep in range(reps):
                mut = []
                for i, seq in enumerate(seqs):
                    L = len(seq)
                    if L <= 1:
                        mut.append(seq)
                        continue
                    k = max(1, min(int(round(frac * L)), L - 1))
                    attn_mat = _valid_token_attn(base_attn[i], base_mask[i], base_spec[i], L)
                    # align length if tokenizer-level valid aa shorter than raw seq
                    L2 = attn_mat.shape[1]
                    s2 = seq[:L2]
                    if len(s2) <= 1:
                        mut.append(seq)
                        continue
                    k2 = max(1, min(k, len(s2) - 1))
                    pos = _pick_positions(attn_mat, strategy, k2, rng)
                    mut.append(_delete_positions(s2, pos))

                z = _infer_logits_only(net, mut, batch_size=batch_size)[:, 0]
                m = _eval_metrics(y, z)
                acc_rep.append(m["acc"])
                f1_rep.append(m["f1"])
                auc_rep.append(m["auroc"])

                # correct-only subset evaluation (fixed subset from baseline)
                if correct_mask.any():
                    m2 = _eval_metrics(y[correct_mask], z[correct_mask])
                else:
                    m2 = {"acc": float("nan"), "f1": float("nan"), "auroc": float("nan")}

                rows.append(
                    {
                        "task": spec.name,
                        "fraction": float(frac),
                        "strategy": strategy,
                        "subset": "correct_only",
                        "baseline_acc": float(accuracy_score(y[correct_mask], base_pred[correct_mask])) if correct_mask.any() else float("nan"),
                        "baseline_f1": float(f1_score(y[correct_mask], base_pred[correct_mask])) if correct_mask.any() else float("nan"),
                        "baseline_auroc": float(roc_auc_score(y[correct_mask], _sigmoid(base_z[correct_mask]))) if correct_mask.any() and len(np.unique(y[correct_mask])) > 1 else float("nan"),
                        "acc": float(m2["acc"]),
                        "f1": float(m2["f1"]),
                        "auroc": float(m2["auroc"]),
                        "acc_drop": float((accuracy_score(y[correct_mask], base_pred[correct_mask]) if correct_mask.any() else np.nan) - m2["acc"]),
                        "f1_drop": float((f1_score(y[correct_mask], base_pred[correct_mask]) if correct_mask.any() else np.nan) - m2["f1"]),
                        "auroc_drop": float((roc_auc_score(y[correct_mask], _sigmoid(base_z[correct_mask])) if correct_mask.any() and len(np.unique(y[correct_mask])) > 1 else np.nan) - m2["auroc"]),
                        "rep": int(rep),
                    }
                )

            # aggregate reps for "all"
            m_base = _eval_metrics(y, base_z)
            row_all = {
                "task": spec.name,
                "fraction": float(frac),
                "strategy": strategy,
                "subset": "all",
                "baseline_acc": float(m_base["acc"]),
                "baseline_f1": float(m_base["f1"]),
                "baseline_auroc": float(m_base["auroc"]),
                "acc": float(np.nanmean(acc_rep)),
                "f1": float(np.nanmean(f1_rep)),
                "auroc": float(np.nanmean(auc_rep)),
                "acc_drop": float(m_base["acc"] - np.nanmean(acc_rep)),
                "f1_drop": float(m_base["f1"] - np.nanmean(f1_rep)),
                "auroc_drop": float(m_base["auroc"] - np.nanmean(auc_rep)),
                "rep": -1,
            }
            rows.append(row_all)

    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models_root", type=str, default="runs/gqp_finetune/esm2_t33_650M_UR50D")
    p.add_argument("--data_root", type=str, default="data_jsonl")
    p.add_argument("--out_dir", type=str, default="outputs/attention_deletion_strategy_search")
    p.add_argument("--fractions", type=str, default="0.05,0.1,0.2,0.3")
    p.add_argument(
        "--strategies",
        type=str,
        default="high_mean_topk,high_max_topk,high_union_prompt_topk,high_mean_window,low_mean_topk,random",
    )
    p.add_argument("--random_repeats", type=int, default=25)
    p.add_argument("--max_samples", type=int, default=320)
    p.add_argument("--sample_mode", type=str, default="random", choices=["first", "random"])
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tasks", type=str, default="", help="Optional comma-separated task names, e.g. hemo,nf")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    tasks = _discover_tasks(args.models_root, args.data_root)
    if not tasks:
        raise SystemExit("No tasks discovered")
    if args.tasks.strip():
        keep = {x.strip() for x in args.tasks.split(",") if x.strip()}
        tasks = [t for t in tasks if t.name in keep]
        if not tasks:
            raise SystemExit(f"No tasks matched --tasks={args.tasks!r}")
    fractions = [float(x.strip()) for x in args.fractions.split(",") if x.strip()]
    strategies = [x.strip() for x in args.strategies.split(",") if x.strip()]

    _ensure_dir(args.out_dir)

    all_rows: List[Dict[str, object]] = []
    for i, t in enumerate(tasks):
        print(f"[search] ({i+1}/{len(tasks)}) task={t.name}")
        rows = run_task(
            t,
            fractions=fractions,
            strategies=strategies,
            random_repeats=max(1, args.random_repeats),
            max_samples=max(0, args.max_samples),
            sample_mode=args.sample_mode,
            batch_size=max(1, args.batch_size),
            device_override=(args.device.strip() or None),
            seed=args.seed + i * 1009,
        )
        all_rows.extend(rows)

    out_json = os.path.join(args.out_dir, "strategy_search_rows.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)

    # summarize best strategies by task and metric on full set
    best = []
    for t in sorted(set(r["task"] for r in all_rows)):
        for frac in fractions:
            sub = [r for r in all_rows if r["task"] == t and r["subset"] == "all" and abs(float(r["fraction"]) - frac) < 1e-12]
            if not sub:
                continue
            best_acc = max(sub, key=lambda r: float(r["acc_drop"]))
            best_f1 = max(sub, key=lambda r: float(r["f1_drop"]))
            best_auc = max(sub, key=lambda r: float(r["auroc_drop"]) if np.isfinite(float(r["auroc_drop"])) else -1e18)
            best.append(
                {
                    "task": t,
                    "fraction": float(frac),
                    "best_acc_drop_strategy": best_acc["strategy"],
                    "best_acc_drop": float(best_acc["acc_drop"]),
                    "best_f1_drop_strategy": best_f1["strategy"],
                    "best_f1_drop": float(best_f1["f1_drop"]),
                    "best_auroc_drop_strategy": best_auc["strategy"],
                    "best_auroc_drop": float(best_auc["auroc_drop"]),
                }
            )

    out_best = os.path.join(args.out_dir, "strategy_search_best.json")
    with open(out_best, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)

    _plot_heatmap([r for r in all_rows if r["subset"] == "all" and abs(float(r["fraction"]) - max(fractions)) < 1e-12], "acc_drop", os.path.join(args.out_dir, "heatmap_acc_drop_fmax.png"))
    _plot_heatmap([r for r in all_rows if r["subset"] == "all" and abs(float(r["fraction"]) - max(fractions)) < 1e-12], "f1_drop", os.path.join(args.out_dir, "heatmap_f1_drop_fmax.png"))
    _plot_heatmap([r for r in all_rows if r["subset"] == "all" and abs(float(r["fraction"]) - max(fractions)) < 1e-12], "auroc_drop", os.path.join(args.out_dir, "heatmap_auroc_drop_fmax.png"))

    print(f"[search] done -> {args.out_dir}")


if __name__ == "__main__":
    main()
