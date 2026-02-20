#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate a trained model and analyze attention at residue/character level.

Implements:
  1) For each peptide, collect attention value for each character; if prompt pooling produces
     multiple prompt attentions (P>1), reduce by max over prompts per token.
  2) Aggregate attention values by peptide label and by character.
  3) Plot the frequency-weighted attention-mass-difference view.

Outputs (under --out_dir):
  - attn_per_char.csv                 long-form per-residue rows
  - attn_stats_by_label_char.csv      summary stats grouped by (label, char)
  - frequency_weighted_attention_mass_difference.png
  - run_args.json                     CLI args snapshot
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
import json
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt

    HAVE_MPL = True
    plt.switch_backend("Agg")
except Exception:
    HAVE_MPL = False
    plt = None

try:
    from tqdm.auto import tqdm

    HAVE_TQDM = True
except Exception:
    HAVE_TQDM = False
    tqdm = None


AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")


def _normalize_task_name(name: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]", "", (name or "").strip().lower())


def _canonical_task_key(name: str) -> str:
    task_alias_to_canonical = {
        "hemo": "hemolysis",
        "hemolysis": "hemolysis",
        "nf": "nonfouling",
        "nonfouling": "nonfouling",
        "sol": "solubility",
        "solubility": "solubility",
    }
    norm = _normalize_task_name(name)
    return task_alias_to_canonical.get(norm, norm)


def load_jsonl_sequences(jsonl_path: str) -> Tuple[List[str], np.ndarray]:
    """
    Single-task JSONL:
      {"sequence": "...", "label": "True"/"False"/1/0}
    Returns labels shape: (N,)
    """
    seqs: List[str] = []
    labels: List[int] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            seq = (r.get("sequence") or "").strip()
            if not seq:
                continue
            lab = r["label"] if "label" in r else r.get("ground_truth", r.get("response"))
            y = 1 if lab == "True" or lab is True or lab == 1 else 0
            seqs.append(seq)
            labels.append(int(y))
    if not seqs:
        raise ValueError(f"No usable sequences in {jsonl_path}")
    return seqs, np.asarray(labels, dtype=np.int64)


def load_jsonl_multitask(jsonl_path: str, task_names: List[str]) -> Tuple[List[str], np.ndarray]:
    """
    Multitask JSONL:
      {"sequence": "...", "labels": {"hemo": 1, "nf": 0, "sol": -1, ...}}
    Missing tasks are treated as -1.
    Returns:
      seqs: List[str]
      labels: (N, T) int64 in {0,1,-1}
    """
    seqs: List[str] = []
    labs: List[List[int]] = []
    task_keys = [_canonical_task_key(t) for t in task_names]

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            seq = (r.get("sequence") or "").strip()
            if not seq:
                continue
            lab_dict_raw: Dict[str, Any] = r.get("labels", {})
            lab_dict = {_canonical_task_key(k): v for k, v in lab_dict_raw.items()}
            row: List[int] = []
            for t in task_keys:
                v = lab_dict.get(t, None)
                if v is None:
                    row.append(-1)
                else:
                    row.append(1 if (v == 1 or v is True or v == "True") else 0)
            seqs.append(seq)
            labs.append(row)
    if not seqs:
        raise ValueError(f"No usable sequences in {jsonl_path}")
    labels_arr = np.asarray(labs, dtype=np.int64)
    valid_per_task = (labels_arr >= 0).sum(axis=0)
    if np.any(valid_per_task == 0):
        missing = [task_names[i] for i, c in enumerate(valid_per_task) if c == 0]
        raise ValueError(
            f"No usable labels for tasks {missing} in {jsonl_path}. "
            f"Check task names or label keys (supported aliases: hemo/Hemolysis, nf/Nonfouling, sol/Solubility)."
        )
    return seqs, labels_arr


def _is_special_token(tok: str) -> bool:
    t = (tok or "").strip().lower()
    if not t:
        return True
    if t in {"[cls]", "[sep]", "[pad]", "[mask]", "[unk]"}:
        return True
    if t in {"<cls>", "<sep>", "<pad>", "<mask>", "<unk>", "<s>", "</s>", "<bos>", "<eos>"}:
        return True
    if (t.startswith("[") and t.endswith("]")) or (t.startswith("<") and t.endswith(">")):
        return True
    if any(k in t for k in ("cls", "sep", "pad", "mask", "unk", "bos", "eos")) and len(t) <= 12:
        return True
    return False


def _clean_token(tok: str) -> str:
    s = (tok or "").strip()
    if not s:
        return ""
    # Common BPE/wordpiece prefixes
    for pfx in ("##", "▁", "Ġ"):
        if s.startswith(pfx):
            s = s[len(pfx) :]
    # For ESM, tokens sometimes look like "A" or "<cls>"; keep letters only for residue alignment.
    s2 = "".join(ch for ch in s if ch.isalpha())
    return s2.upper()


def _default_out_dir(model_dir: str) -> str:
    return os.path.join(model_dir, "attn_char_analysis")


def _load_split(test_json: str, multitask_mode: str, task_names: Sequence[str]) -> Tuple[List[str], np.ndarray]:
    if multitask_mode == "joint":
        seqs, y = load_jsonl_multitask(test_json, list(task_names))
        return seqs, y
    seqs, y1 = load_jsonl_sequences(test_json)
    return seqs, y1


def _extract_label(y: np.ndarray, idx: int, multitask_mode: str, task_idx: int) -> Optional[int]:
    arr = np.asarray(y)
    if idx < 0 or idx >= arr.shape[0]:
        return None
    if arr.ndim == 1:
        v = int(arr[idx])
        return None if v < 0 else v
    if multitask_mode != "joint":
        v = int(arr[idx, 0])
        return None if v < 0 else v
    if task_idx < 0 or task_idx >= arr.shape[1]:
        return None
    v = int(arr[idx, task_idx])
    return None if v < 0 else v


def _reduce_attn_to_token_scores(attn: torch.Tensor, multitask_mode: str, task_idx: int) -> np.ndarray:
    """
    Return per-token attention scores as (B, L) numpy.

    - joint multitask: attn can be (B, T, P, L) or (B, T, 1, L)
    - single task: attn can be (B, P, L) or (B, 1, L) or (B, L)
    Reduction:
      - if multiple prompt attentions exist (P>1), take max over prompts;
      - for other channel dims (e.g. 1), max is identity.
    """
    # Lazy import so the script can run in "analysis-only" mode without torch installed.
    import torch  # type: ignore

    a = attn
    if multitask_mode == "joint" and a.ndim >= 4:
        a = a[:, task_idx]  # (B, P, L) or (B, 1, L)
    # Normalize shapes to (B, C, L) then reduce max over C -> (B, L)
    if a.ndim == 2:
        out = a
    elif a.ndim == 3:
        # out = a.max(dim=1).values
        out = a.mean(dim=1)
    else:
        # Fallback: flatten middle dims into channels
        if a.ndim < 2:
            raise ValueError(f"Unexpected attention tensor shape: {tuple(a.shape)}")
        b = a.size(0)
        l = a.size(-1)
        mid = int(torch.prod(torch.tensor(a.shape[1:-1])).item()) if a.ndim > 3 else 1
        out = a.reshape(b, mid, l).max(dim=1).values
    return out.detach().cpu().numpy().astype(np.float32, copy=False)


def _align_tokens_to_seq(seq: str, tokens: Sequence[str], scores: np.ndarray) -> List[float]:
    """
    Align cleaned residue tokens to raw sequence.
    If a token represents multiple letters, its attention is assigned to each covered character.
    """
    seq_u = (seq or "").strip().upper()
    out: List[float] = [float("nan")] * len(seq_u)
    j = 0
    for tok, sc in zip(tokens, scores):
        if j >= len(seq_u):
            break
        t = _clean_token(tok)
        if not t:
            continue
        # Best-effort greedy alignment
        if seq_u.startswith(t, j):
            for k in range(len(t)):
                if j + k < len(out):
                    out[j + k] = float(sc)
            j += len(t)
        elif len(t) == 1:
            # Try to resync by scanning forward a bit
            found = seq_u.find(t, j, min(len(seq_u), j + 8))
            if found != -1:
                j = found
                out[j] = float(sc)
                j += 1
        else:
            found = seq_u.find(t, j, min(len(seq_u), j + max(16, len(t) * 2)))
            if found != -1:
                j = found
                for k in range(len(t)):
                    if j + k < len(out):
                        out[j + k] = float(sc)
                j += len(t)
    return out


def _per_char_attention(
    seq: str,
    token_scores: np.ndarray,
    tokens: Optional[Sequence[str]],
    attn_mask: Optional[np.ndarray],
    spec_mask: Optional[np.ndarray],
) -> Tuple[str, List[float]]:
    seq_u = (seq or "").strip().upper()
    if not seq_u:
        return "", []

    L = int(token_scores.shape[0])
    mask = np.ones((L,), dtype=bool)
    if attn_mask is not None:
        m = np.asarray(attn_mask).astype(bool, copy=False)
        if m.ndim == 1:
            mask &= m[:L]
    if spec_mask is not None:
        s = np.asarray(spec_mask).astype(np.int64, copy=False)
        if s.ndim == 1:
            mask &= (s[:L] == 0)
    elif tokens is not None:
        # Heuristic fallback for special tokens
        keep = np.ones((L,), dtype=bool)
        for i in range(min(L, len(tokens))):
            if _is_special_token(tokens[i]):
                keep[i] = False
        mask &= keep

    idxs = np.nonzero(mask)[0].tolist()
    scores_res = token_scores[idxs] if idxs else np.asarray([], dtype=np.float32)

    if scores_res.size == len(seq_u):
        return seq_u, scores_res.astype(float).tolist()

    if tokens is None or not idxs:
        # Fallback: truncate/pad by length
        n = min(len(seq_u), int(scores_res.size))
        out = [float("nan")] * len(seq_u)
        for i in range(n):
            out[i] = float(scores_res[i])
        return seq_u, out

    toks_res = [tokens[i] for i in idxs if i < len(tokens)]
    aligned = _align_tokens_to_seq(seq_u, toks_res, np.asarray(scores_res, dtype=np.float32))
    if any(np.isfinite(v) for v in aligned):
        return seq_u, aligned

    # Last resort: order-based mapping on common prefix
    n = min(len(seq_u), int(scores_res.size))
    out = [float("nan")] * len(seq_u)
    for i in range(n):
        out[i] = float(scores_res[i])
    return seq_u, out


def _aa_sort_key(ch: str) -> Tuple[int, str]:
    c = (ch or "").upper()
    if c in AA_ORDER:
        return (0, str(AA_ORDER.index(c)))
    return (1, c)


def _summary_stats(values: Sequence[float]) -> Dict[str, Any]:
    v = np.asarray(list(values), dtype=np.float32)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    q25, q50, q75 = np.quantile(v, [0.25, 0.50, 0.75]).tolist()
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
        "min": float(np.min(v)),
        "q25": float(q25),
        "median": float(q50),
        "q75": float(q75),
        "max": float(np.max(v)),
    }


def _plot_mass_diff_label1_minus_label0(out_path: str, values_by_label_char: Dict[int, Dict[str, List[float]]]) -> None:
    """
    Plot frequency-weighted "attention mass" difference:
      M_y(aa) = E[ attn * 1(token=aa) | y ]
            = (sum_attn_y_aa) / (total_token_count_y)
      ΔM(aa) = M_1(aa) - M_0(aa)

    This answers: overall dataset-level contribution difference, automatically weighting by frequency.
    """
    if not HAVE_MPL or plt is None:
        return
    v0 = values_by_label_char.get(0, {})
    v1 = values_by_label_char.get(1, {})
    if not v0 or not v1:
        return

    sum0: Dict[str, float] = {}
    sum1: Dict[str, float] = {}
    n0: Dict[str, int] = {}
    n1: Dict[str, int] = {}

    total_n0 = 0
    total_n1 = 0
    total_sum0 = 0.0
    total_sum1 = 0.0

    chars = sorted(set(v0.keys()) | set(v1.keys()), key=_aa_sort_key)
    for ch in chars:
        a0 = np.asarray(v0.get(ch, []), dtype=np.float32)
        a0 = a0[np.isfinite(a0)]
        if a0.size > 0:
            s0 = float(np.sum(a0))
            c0 = int(a0.size)
            sum0[ch] = s0
            n0[ch] = c0
            total_sum0 += s0
            total_n0 += c0

        a1 = np.asarray(v1.get(ch, []), dtype=np.float32)
        a1 = a1[np.isfinite(a1)]
        if a1.size > 0:
            s1 = float(np.sum(a1))
            c1 = int(a1.size)
            sum1[ch] = s1
            n1[ch] = c1
            total_sum1 += s1
            total_n1 += c1

    if total_n0 <= 0 or total_n1 <= 0:
        return

    # M_y(aa) = sum(attn for aa in label y) / total_count_y
    m0: Dict[str, float] = {}
    m1: Dict[str, float] = {}
    for ch in chars:
        if ch in sum0:
            m0[ch] = float(sum0[ch] / max(1, total_n0))
        if ch in sum1:
            m1[ch] = float(sum1[ch] / max(1, total_n1))

    deltas: Dict[str, float] = {}
    support: Dict[str, int] = {}
    for ch in chars:
        if ch not in m0 or ch not in m1:
            continue
        deltas[ch] = float(m1[ch] - m0[ch])
        support[ch] = int(n0.get(ch, 0) + n1.get(ch, 0))

    if not deltas:
        return

    def _fmt_count_short(n: int) -> str:
        nn = int(n)
        if nn >= 1_000_000_000:
            return f"{nn // 1_000_000_000}B"
        if nn >= 1_000_000:
            return f"{nn // 1_000_000}M"
        if nn >= 1_000:
            return f"{nn // 1_000}k"
        return str(nn)

    chars_by_delta = sorted(deltas.keys(), key=lambda c: deltas[c], reverse=True)
    x = np.arange(len(chars_by_delta), dtype=int)
    bar_vals = np.asarray([deltas[ch] for ch in chars_by_delta], dtype=np.float32)

    max_abs = float(np.max(np.abs(bar_vals)))
    lim = max(1e-6, max_abs * 1.25)
    # Add a tiny padding so bars don't touch the boundary visually.
    lim = float(lim + 0.02 * lim)

    # Discrete sign colors (no middle color):
    #   ΔM > 0: #C93735 (red)
    #   ΔM < 0: #333A8C (blue)
    # Alpha: minimum 0.6, increases with |ΔM|.
    def _rgba_for_value(v: float) -> Tuple[float, float, float, float]:
        import matplotlib.colors as mcolors

        a = float(abs(v) / max(lim, 1e-12))
        alpha = 0.60 + 0.40 * max(0.0, min(1.0, a))
        base = "#C93735" if v >= 0 else "#333A8C"
        r, g, b, _ = mcolors.to_rgba(base)
        return (r, g, b, alpha)

    bar_colors = [_rgba_for_value(float(v)) for v in bar_vals.tolist()]

    # Swap axes: x=aa, y=ΔM. Wider but shorter figure.
    fig_w = max(11.6, 0.58 * len(chars_by_delta) + 3.4)
    fig_h = 5.2
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_subplot(1, 1, 1)
    ax.bar(x, bar_vals.tolist(), color=bar_colors, edgecolor="none", width=0.78)
    ax.set_xticks(x, labels=chars_by_delta)
    ax.set_xlabel("", fontsize=20, labelpad=10)
    ax.set_ylabel(r"$\Delta M(\mathrm{aa})$", fontsize=22, rotation=90, labelpad=12)
    ax.axhline(0.0, color="#222222", linewidth=1.0, alpha=0.7)
    ax.grid(True, axis="y", alpha=0.18, linestyle="--", linewidth=0.8)
    ax.set_ylim(-lim, lim)
    ax.tick_params(axis="both", labelsize=17)
    ax.tick_params(axis="x", pad=6)
    ax.tick_params(axis="y", pad=8)
    ax.set_facecolor("#FFFFFF")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_alpha(0.35)
    ax.spines["bottom"].set_alpha(0.35)

    # Annotate support n0+n1 near bar tip
    for xi, ch in enumerate(chars_by_delta):
        v = float(deltas[ch])
        n = int(support.get(ch, 0))
        if n <= 0:
            continue
        pad = lim * 0.05
        y_text = v + (pad if v >= 0 else -pad)
        va = "bottom" if v >= 0 else "top"
        ax.text(xi, y_text, _fmt_count_short(n), va=va, ha="center", fontsize=13, color="#444444", alpha=0.92)

    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", type=str, required=True)
    p.add_argument("--test_json", type=str, required=True)
    p.add_argument(
        "--attn_jsonl",
        type=str,
        default=None,
        help="Optional: analyze a precomputed attention JSONL dump (skips model forward).",
    )
    p.add_argument("--out_dir", type=str, default=None)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--prefer_best", dest="prefer_best", action="store_true", help="Prefer gqp_model_best.pt (default).")
    g.add_argument("--prefer_last", dest="prefer_best", action="store_false", help="Prefer gqp_model.pt (last).")
    p.set_defaults(prefer_best=True)
    p.add_argument("--batch_size", type=int, default=0, help="Override cfg.batch_size (0 keeps cfg).")
    p.add_argument("--max_samples", type=int, default=0, help="Limit number of samples for quick runs (0 = all).")

    p.add_argument("--multitask_mode", type=str, default="none", choices=["none", "joint"])
    p.add_argument("--task_names", type=str, default="hemo,nf,sol", help="Used when --multitask_mode=joint.")
    p.add_argument("--task_idx", type=int, default=0, help="Used when --multitask_mode=joint.")

    p.add_argument("--no_plot", action="store_true", default=False)
    return p


def _finalize_and_write_outputs(
    *,
    out_dir: str,
    values_by_char: Dict[str, List[float]],
    values_by_label_char: Dict[int, Dict[str, List[float]]],
    no_plot: bool,
) -> None:
    out_stats_csv = os.path.join(out_dir, "attn_stats_by_label_char.csv")
    out_mass_diff_png = os.path.join(out_dir, "frequency_weighted_attention_mass_difference.png")

    labels_sorted = sorted(values_by_label_char.keys())
    chars_sorted = sorted(values_by_char.keys(), key=_aa_sort_key)

    with open(out_stats_csv, "w", encoding="utf-8", newline="") as fh:
        fieldnames = ["label", "char", "n", "mean", "std", "min", "q25", "median", "q75", "max"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for lab in labels_sorted:
            for ch in chars_sorted:
                stats = _summary_stats(values_by_label_char[lab].get(ch, []))
                if stats.get("n", 0) <= 0:
                    continue
                row = {"label": int(lab), "char": ch, **stats}
                writer.writerow(row)

    if not bool(no_plot):
        _plot_mass_diff_label1_minus_label0(out_mass_diff_png, values_by_label_char=values_by_label_char)


def _run_from_attn_jsonl(
    *,
    attn_jsonl: str,
    test_json: str,
    out_dir: str,
    multitask_mode: str,
    task_names: Sequence[str],
    task_idx: int,
    max_samples: int,
    no_plot: bool,
) -> None:
    seqs, y = _load_split(test_json, multitask_mode, task_names=task_names)
    if int(max_samples) > 0:
        n = min(len(seqs), int(max_samples))
        seqs = seqs[:n]
        y = np.asarray(y)[:n]

    out_rows_csv = os.path.join(out_dir, "attn_per_char.csv")

    values_by_char: Dict[str, List[float]] = defaultdict(list)
    values_by_label_char: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    # Index attention dumps by idx for quick lookup
    recs: Dict[int, Dict[str, Any]] = {}
    with open(attn_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "idx" not in r:
                continue
            recs[int(r["idx"])] = r

    with open(out_rows_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["idx", "label", "sequence", "pos", "pos1", "char", "attn"],
        )
        writer.writeheader()

        for idx, seq in enumerate(seqs):
            if idx not in recs:
                continue
            r = recs[idx]
            tokens = r.get("tokens", None)
            attn_mat = np.asarray(r.get("attn", []), dtype=np.float32)
            if attn_mat.ndim == 1:
                token_scores = attn_mat
            elif attn_mat.ndim == 2:
                token_scores = np.max(attn_mat, axis=0)
            else:
                token_scores = attn_mat.reshape(-1, attn_mat.shape[-1]).max(axis=0)

            label = _extract_label(y, idx, multitask_mode=multitask_mode, task_idx=int(task_idx))
            seq_u, per_char = _per_char_attention(
                seq,
                token_scores,
                tokens=tokens,
                attn_mask=None,
                spec_mask=None,
            )
            if not seq_u or not per_char:
                continue

            for pos0, (ch, sc) in enumerate(zip(seq_u, per_char)):
                writer.writerow(
                    {
                        "idx": int(idx),
                        "label": "" if label is None else int(label),
                        "sequence": seq,
                        "pos": int(pos0),
                        "pos1": int(pos0 + 1),
                        "char": ch,
                        "attn": "" if not np.isfinite(sc) else f"{float(sc):.8f}",
                    }
                )
                if np.isfinite(sc):
                    values_by_char[ch].append(float(sc))
                    if label is not None:
                        values_by_label_char[int(label)][ch].append(float(sc))

    _finalize_and_write_outputs(
        out_dir=out_dir,
        values_by_char=values_by_char,
        values_by_label_char=values_by_label_char,
        no_plot=no_plot,
    )

    print(f"[done] per-residue rows -> {out_rows_csv}")
    print(f"[done] stats (label,char) -> {os.path.join(out_dir, 'attn_stats_by_label_char.csv')}")
    if not bool(no_plot):
        if HAVE_MPL:
            if 0 in values_by_label_char and 1 in values_by_label_char:
                print(
                    f"[done] frequency-weighted attention mass difference -> "
                    f"{os.path.join(out_dir, 'frequency_weighted_attention_mass_difference.png')}"
                )
        else:
            print("[warn] matplotlib not available; skip plot")


def _run_from_model(
    *,
    model_dir: str,
    test_json: str,
    out_dir: str,
    prefer_best: bool,
    batch_size: int,
    multitask_mode: str,
    task_names: Sequence[str],
    task_idx: int,
    max_samples: int,
    no_plot: bool,
) -> None:
    try:
        import torch  # type: ignore
    except Exception as e:
        raise SystemExit(
            "Missing dependency: torch. Install torch, or run analysis-only with --attn_jsonl."
        ) from e

    from gqp.io.checkpoint import load_checkpoint  # imports torch
    from gqp.config import resolve_device  # imports torch

    net, cfg, _ = load_checkpoint(model_dir, prefer_best=bool(prefer_best))
    device = resolve_device(getattr(cfg, "device", "cpu"))
    net.to(device)
    net.eval()

    bs = int(batch_size) if int(batch_size) > 0 else int(getattr(cfg, "batch_size", 16))
    bs = max(1, bs)

    seqs, y = _load_split(test_json, multitask_mode, task_names)
    if int(max_samples) > 0:
        n = min(len(seqs), int(max_samples))
        seqs = seqs[:n]
        y = np.asarray(y)[:n]

    out_rows_csv = os.path.join(out_dir, "attn_per_char.csv")

    values_by_char: Dict[str, List[float]] = defaultdict(list)
    values_by_label_char: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    iterator: Iterable[int] = range(0, len(seqs), bs)
    if HAVE_TQDM and tqdm is not None:
        iterator = tqdm(iterator, desc="eval+char-attn", total=int(np.ceil(len(seqs) / bs)))

    with open(out_rows_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["idx", "label", "sequence", "pos", "pos1", "char", "attn"],
        )
        writer.writeheader()

        for base in iterator:
            batch_seqs = seqs[base : min(len(seqs), base + bs)]
            with torch.no_grad():
                _, attn_t = net(batch_seqs)

            token_scores = _reduce_attn_to_token_scores(attn_t, multitask_mode=multitask_mode, task_idx=int(task_idx))

            tokens_batch = getattr(getattr(net, "backbone", None), "_last_tokens", None)
            attn_mask_batch = getattr(getattr(net, "backbone", None), "_last_attn_mask", None)
            spec_mask_batch = getattr(getattr(net, "backbone", None), "_last_spec_mask", None)

            attn_mask_np = attn_mask_batch.detach().cpu().numpy() if attn_mask_batch is not None else None
            spec_mask_np = spec_mask_batch.detach().cpu().numpy() if spec_mask_batch is not None else None

            for bi, seq in enumerate(batch_seqs):
                idx = base + bi
                label = _extract_label(y, idx, multitask_mode=multitask_mode, task_idx=int(task_idx))

                tokens = None
                if tokens_batch is not None and bi < len(tokens_batch):
                    tokens = tokens_batch[bi]

                mask_ex = attn_mask_np[bi] if attn_mask_np is not None and bi < attn_mask_np.shape[0] else None
                spec_ex = spec_mask_np[bi] if spec_mask_np is not None and bi < spec_mask_np.shape[0] else None
                seq_u, per_char = _per_char_attention(
                    seq,
                    token_scores[bi],
                    tokens=tokens,
                    attn_mask=mask_ex,
                    spec_mask=spec_ex,
                )
                if not seq_u or not per_char:
                    continue

                for pos0, (ch, sc) in enumerate(zip(seq_u, per_char)):
                    writer.writerow(
                        {
                            "idx": int(idx),
                            "label": "" if label is None else int(label),
                            "sequence": seq,
                            "pos": int(pos0),
                            "pos1": int(pos0 + 1),
                            "char": ch,
                            "attn": "" if not np.isfinite(sc) else f"{float(sc):.8f}",
                        }
                    )
                    if np.isfinite(sc):
                        values_by_char[ch].append(float(sc))
                        if label is not None:
                            values_by_label_char[int(label)][ch].append(float(sc))

    _finalize_and_write_outputs(
        out_dir=out_dir,
        values_by_char=values_by_char,
        values_by_label_char=values_by_label_char,
        no_plot=no_plot,
    )

    print(f"[done] per-residue rows -> {out_rows_csv}")
    print(f"[done] stats (label,char) -> {os.path.join(out_dir, 'attn_stats_by_label_char.csv')}")
    if not bool(no_plot):
        if HAVE_MPL:
            if 0 in values_by_label_char and 1 in values_by_label_char:
                print(
                    f"[done] frequency-weighted attention mass difference -> "
                    f"{os.path.join(out_dir, 'frequency_weighted_attention_mass_difference.png')}"
                )
        else:
            print("[warn] matplotlib not available; skip plot")


def main() -> int:
    args = build_argparser().parse_args()
    out_dir = args.out_dir or _default_out_dir(args.model_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "run_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    multitask_mode = str(args.multitask_mode or "none")
    task_names = [s.strip() for s in str(args.task_names or "").split(",") if s.strip()]

    if args.attn_jsonl:
        _run_from_attn_jsonl(
            attn_jsonl=str(args.attn_jsonl),
            test_json=str(args.test_json),
            out_dir=out_dir,
            multitask_mode=multitask_mode,
            task_names=task_names,
            task_idx=int(args.task_idx),
            max_samples=int(args.max_samples),
            no_plot=bool(args.no_plot),
        )
        return 0

    if multitask_mode == "joint" and not task_names:
        task_names = ["hemo", "nf", "sol"]

    _run_from_model(
        model_dir=str(args.model_dir),
        test_json=str(args.test_json),
        out_dir=out_dir,
        prefer_best=bool(args.prefer_best),
        batch_size=int(args.batch_size),
        multitask_mode=multitask_mode,
        task_names=task_names,
        task_idx=int(args.task_idx),
        max_samples=int(args.max_samples),
        no_plot=bool(args.no_plot),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
