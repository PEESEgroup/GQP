#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
In-silico mutagenesis (ISM) + controlled substitution effect (CSE) for peptide classifiers.

Implements:
  - ISM: single AA substitution scan; record delta in log-odds space (delta-logit).
  - AA appears multiple times in a sequence: supports (1) within-sequence mean (recommended)
    and (2) per-sequence random pick among occurrences with repeats (recommended for CI).
  - Controlled CSE: stratify by sequence-level confounders (L, Q, H) and aggregate via g-formula
    style reweighting (within-from-AA strata weights).

Outputs:
  - cse_results.json: matrices + CIs (optional) + metadata
  - cse_results.npz: raw numpy arrays for downstream work
  - plots (optional): heatmaps, intervenability bars, controlled vs uncontrolled, attention vs CSE scatter

Notes:
  - Uses model logits directly, so delta-logit = (logits_mut - logits_base) / temperature.
  - Runtime requires torch + transformers (same as training/eval in this repo).
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import math
import subprocess
import time
from contextlib import nullcontext
from dataclasses import dataclass
from queue import Queue
from threading import Thread
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt  # type: ignore

    HAVE_MPL = True
    plt.switch_backend("Agg")
except Exception:
    HAVE_MPL = False
    plt = None

try:
    from tqdm.auto import tqdm  # type: ignore

    HAVE_TQDM = True
except Exception:
    HAVE_TQDM = False
    tqdm = None


AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA20)}
HYDROPHOBIC_SET = set("AVLIMFWY")


def _read_calib_temperature(model_dir: str, calib_json: Optional[str]) -> float:
    path = calib_json or os.path.join(model_dir, "calib.json")
    if not path or not os.path.isfile(path):
        return 1.0
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        T = float(d.get("temperature", 1.0))
        return max(T, 1e-3)
    except Exception:
        return 1.0


def _load_sequences_any(jsonl_path: str, multitask_mode: str, task_names: Sequence[str]) -> List[str]:
    mode = (multitask_mode or "none").strip().lower()
    if mode == "joint":
        from gqp.data.io import load_jsonl_multitask

        seqs, _y = load_jsonl_multitask(jsonl_path, list(task_names))
        return list(seqs)
    from gqp.data.io import load_jsonl_sequences

    seqs, _y = load_jsonl_sequences(jsonl_path)
    return list(seqs)


def _mutate(seq: str, pos: int, aa_to: str) -> str:
    return f"{seq[:pos]}{aa_to}{seq[pos + 1:]}"


def _net_charge(seq: str, h_weight: float = 0.1, include_termini: bool = False) -> float:
    s = (seq or "").upper()
    pos = s.count("K") + s.count("R") + h_weight * s.count("H")
    neg = s.count("D") + s.count("E")
    q = float(pos - neg)
    if include_termini and s:
        q += 0.0
    return q


def _hydrophobic_frac(seq: str) -> float:
    s = (seq or "").upper()
    L = max(1, len(s))
    return float(sum(1 for ch in s if ch in HYDROPHOBIC_SET) / L)


def _coerce_logits_array(logits: np.ndarray) -> np.ndarray:
    a = np.asarray(logits)
    if a.ndim == 1:
        a = a[:, None]
    return a


def _rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, x.size + 1, dtype=float)
    xs = x[order]
    i = 0
    while i < xs.size:
        j = i + 1
        while j < xs.size and xs[j] == xs[i]:
            j += 1
        if j - i > 1:
            r = 0.5 * (ranks[order[i]] + ranks[order[j - 1]])
            ranks[order[i:j]] = r
        i = j
    return ranks


def _spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return float("nan")
    rx = _rankdata(x[m])
    ry = _rankdata(y[m])
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt((rx * rx).sum()) * np.sqrt((ry * ry).sum()))
    if denom <= 0:
        return float("nan")
    return float((rx * ry).sum() / denom)


@dataclass(frozen=True)
class Confounders:
    length: int
    charge: float
    hydrophobic_frac: float
    stratum: int


def _make_strata(
    seqs: Sequence[str],
    l_bin: int,
    q_bin: float,
    h_bin: float,
    h_weight: float,
    include_termini: bool,
) -> Tuple[List[Confounders], int]:
    if l_bin <= 0:
        l_bin = 1
    q_bin = float(q_bin) if float(q_bin) > 0 else 1.0
    h_bin = float(h_bin) if float(h_bin) > 0 else 0.05

    Lb = np.array([len(s) for s in seqs], dtype=int)
    Qv = np.array([_net_charge(s, h_weight=h_weight, include_termini=include_termini) for s in seqs], dtype=float)
    Hv = np.array([_hydrophobic_frac(s) for s in seqs], dtype=float)

    l_ids = (Lb // int(l_bin)).astype(int)
    q_ids = np.floor(Qv / q_bin).astype(int)
    h_ids = np.floor(Hv / h_bin).astype(int)

    q_min, q_max = int(q_ids.min()), int(q_ids.max())
    h_min, h_max = int(h_ids.min()), int(h_ids.max())
    q_span = int(q_max - q_min + 1)
    h_span = int(h_max - h_min + 1)

    q_ids2 = q_ids - q_min
    h_ids2 = h_ids - h_min
    stratum = (l_ids * q_span + q_ids2) * h_span + h_ids2
    n_strata = int(stratum.max()) + 1 if stratum.size else 0

    confs: List[Confounders] = []
    for i in range(len(seqs)):
        confs.append(
            Confounders(
                length=int(Lb[i]),
                charge=float(Qv[i]),
                hydrophobic_frac=float(Hv[i]),
                stratum=int(stratum[i]),
            )
        )
    return confs, n_strata


def _infer_logits(net: Any, seqs: List[str]) -> np.ndarray:
    return _infer_logits_batched(net, seqs, batch_size=len(seqs))


def _is_oom_error(e: BaseException) -> bool:
    msg = str(e).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _clear_backbone_token_cache(net: Any) -> None:
    bb = getattr(net, "backbone", None)
    cache = getattr(bb, "_token_cache", None)
    if isinstance(cache, dict):
        lock = getattr(bb, "_token_cache_lock", None)
        if lock is not None:
            try:
                with lock:
                    cache.clear()
                return
            except Exception:
                pass
        cache.clear()


def _prefill_backbone_token_cache(net: Any, seqs: List[str]) -> None:
    bb = getattr(net, "backbone", None)
    fn = getattr(bb, "prefill_token_cache", None)
    if callable(fn):
        fn(seqs)


def _evict_backbone_token_cache(net: Any, seqs: List[str]) -> None:
    bb = getattr(net, "backbone", None)
    fn = getattr(bb, "evict_token_cache", None)
    if callable(fn):
        fn(seqs)


def _infer_logits_batched(
    net: Any,
    seqs: List[str],
    *,
    batch_size: int,
    amp: str = "off",
    tf32: bool = False,
    clear_token_cache: bool = False,
) -> np.ndarray:
    import torch  # local import for a cleaner error when torch is missing

    if not seqs:
        return np.zeros((0, 1), dtype=np.float32)

    batch_size = max(1, int(batch_size))
    try:
        dev_type = next(net.parameters()).device.type  # type: ignore[attr-defined]
    except Exception:
        dev_type = "cuda" if torch.cuda.is_available() else "cpu"

    if tf32 and dev_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp = str(amp or "off").strip().lower()
    if amp == "auto":
        amp = "bf16" if (dev_type == "cuda" and torch.cuda.is_bf16_supported()) else ("fp16" if dev_type == "cuda" else "off")
    if amp in {"bf16", "bfloat16"}:
        amp_dtype = torch.bfloat16
    elif amp in {"fp16", "float16"}:
        amp_dtype = torch.float16
    else:
        amp_dtype = None
    autocast_ctx = (
        torch.autocast(device_type=dev_type, dtype=amp_dtype)
        if (amp_dtype is not None and hasattr(torch, "autocast"))
        else nullcontext()
    )

    outs: List[np.ndarray] = []
    i = 0
    while i < len(seqs):
        bs = min(batch_size, len(seqs) - i)
        chunk = seqs[i : i + bs]
        try:
            with torch.inference_mode(), autocast_ctx:
                logits_t, _attn_t = net(chunk)
                logits_t = torch.nan_to_num(logits_t, nan=0.0, posinf=30.0, neginf=-30.0).clamp_(-30.0, 30.0)
                # numpy doesn't support bfloat16; cast before .cpu().numpy()
                if logits_t.dtype == torch.bfloat16:
                    logits_t = logits_t.to(dtype=torch.float32)
                outs.append(logits_t.detach().cpu().numpy())
            i += bs
        except RuntimeError as e:
            if _is_oom_error(e) and bs > 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                batch_size = max(1, bs // 2)
                continue
            raise
        finally:
            if clear_token_cache:
                _clear_backbone_token_cache(net)
    return _coerce_logits_array(np.concatenate(outs, axis=0))


def _seq_from_presence(seq: str) -> np.ndarray:
    s = (seq or "").upper()
    present = np.zeros((len(AA20),), dtype=bool)
    for ch in s:
        j = AA_TO_IDX.get(ch, None)
        if j is not None:
            present[j] = True
    return present


def _ism_mean_effects_for_seq(
    net: Any,
    seq: str,
    temperature: float,
    mut_batch_size: int,
    amp: str,
    tf32: bool,
    clear_token_cache: bool,
    prefetch_tokens: bool,
    prefetch_queue: int,
) -> Tuple[np.ndarray, np.ndarray]:
    base = _infer_logits_batched(
        net,
        [seq],
        batch_size=1,
        amp=amp,
        tf32=tf32,
        clear_token_cache=clear_token_cache,
    )[0]  # (K,)
    K = int(base.shape[0])
    sums = np.zeros((20, 20, K), dtype=np.float64)
    cnts = np.zeros((20, 20), dtype=np.int64)

    seq_u = (seq or "").upper()
    if not prefetch_tokens:
        mutants: List[str] = []
        from_ids: List[int] = []
        to_ids: List[int] = []

    def _accumulate(logits_mut: np.ndarray, f: np.ndarray, t: np.ndarray) -> None:
        nonlocal sums, cnts
        delta = (logits_mut - base[None, :]) / max(float(temperature), 1e-3)
        flat = f * 20 + t
        cnts += np.bincount(flat, minlength=400).reshape(20, 20)
        for k in range(int(delta.shape[1])):
            sums[:, :, k] += np.bincount(flat, weights=delta[:, k], minlength=400).reshape(20, 20)

    def _iter_chunks():
        mutants: List[str] = []
        from_ids: List[int] = []
        to_ids: List[int] = []
        for i, ch in enumerate(seq_u):
            fi = AA_TO_IDX.get(ch, None)
            if fi is None:
                continue
            for tj, aa_to in enumerate(AA20):
                if aa_to == ch:
                    continue
                mutants.append(_mutate(seq_u, i, aa_to))
                from_ids.append(fi)
                to_ids.append(tj)
                if len(mutants) >= int(mut_batch_size):
                    yield mutants, np.asarray(from_ids, dtype=int), np.asarray(to_ids, dtype=int)
                    mutants, from_ids, to_ids = [], [], []
        if mutants:
            yield mutants, np.asarray(from_ids, dtype=int), np.asarray(to_ids, dtype=int)

    if not prefetch_tokens:
        for mutants, f, t in _iter_chunks():
            logits_mut = _infer_logits_batched(
                net,
                mutants,
                batch_size=int(mut_batch_size),
                amp=amp,
                tf32=tf32,
                clear_token_cache=clear_token_cache,
            )
            _accumulate(logits_mut, f, t)
        return sums, cnts

    q: Queue[object] = Queue(maxsize=max(1, int(prefetch_queue)))
    stop = object()
    errors: List[BaseException] = []

    def _producer():
        try:
            for muts, f, t in _iter_chunks():
                _prefill_backbone_token_cache(net, muts)
                q.put((muts, f, t))
        except BaseException as e:
            errors.append(e)
        finally:
            q.put(stop)

    th = Thread(target=_producer, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is stop:
            break
        muts, f, t = item  # type: ignore[misc]
        logits_mut = _infer_logits_batched(
            net,
            list(muts),
            batch_size=int(mut_batch_size),
            amp=amp,
            tf32=tf32,
            clear_token_cache=False,
        )
        _accumulate(logits_mut, f, t)
        if clear_token_cache:
            _evict_backbone_token_cache(net, list(muts))
    th.join()
    if errors:
        raise errors[0]
    if clear_token_cache:
        _clear_backbone_token_cache(net)
    return sums, cnts


def _ism_randompos_effects_for_seq(
    net: Any,
    seq: str,
    temperature: float,
    mut_batch_size: int,
    amp: str,
    tf32: bool,
    clear_token_cache: bool,
    rng: np.random.Generator,
    repeats: int,
    prefetch_tokens: bool,
    prefetch_queue: int,
) -> Tuple[np.ndarray, np.ndarray]:
    repeats = max(1, int(repeats))
    base = _infer_logits_batched(
        net,
        [seq],
        batch_size=1,
        amp=amp,
        tf32=tf32,
        clear_token_cache=clear_token_cache,
    )[0]  # (K,)
    K = int(base.shape[0])
    sums = np.zeros((20, 20, K), dtype=np.float64)
    cnts = np.zeros((20, 20), dtype=np.int64)

    seq_u = (seq or "").upper()
    pos_by_from: List[List[int]] = [[] for _ in range(20)]
    for i, ch in enumerate(seq_u):
        fi = AA_TO_IDX.get(ch, None)
        if fi is not None:
            pos_by_from[fi].append(i)

    pos_arrs: List[Optional[np.ndarray]] = []
    for positions in pos_by_from:
        pos_arrs.append(np.asarray(positions, dtype=int) if positions else None)

    def _accumulate(logits_mut: np.ndarray, f: np.ndarray, t: np.ndarray) -> None:
        nonlocal sums, cnts
        delta = (logits_mut - base[None, :]) / max(float(temperature), 1e-3)
        flat = f * 20 + t
        cnts += np.bincount(flat, minlength=400).reshape(20, 20)
        for k in range(int(delta.shape[1])):
            sums[:, :, k] += np.bincount(flat, weights=delta[:, k], minlength=400).reshape(20, 20)

    # For reproducibility: sample selected positions in the main thread first, then let the producer build mutants.
    picks: List[Tuple[int, int]] = []
    for _r in range(repeats):
        for fi, arr in enumerate(pos_arrs):
            if arr is None or int(arr.size) == 0:
                continue
            j = int(rng.integers(0, int(arr.size)))
            picks.append((fi, int(arr[j])))

    def _iter_chunks():
        mutants: List[str] = []
        from_ids: List[int] = []
        to_ids: List[int] = []
        for fi, pos in picks:
            from_aa = AA20[fi]
            for tj, aa_to in enumerate(AA20):
                if aa_to == from_aa:
                    continue
                mutants.append(_mutate(seq_u, pos, aa_to))
                from_ids.append(fi)
                to_ids.append(tj)
                if len(mutants) >= int(mut_batch_size):
                    yield mutants, np.asarray(from_ids, dtype=int), np.asarray(to_ids, dtype=int)
                    mutants, from_ids, to_ids = [], [], []
        if mutants:
            yield mutants, np.asarray(from_ids, dtype=int), np.asarray(to_ids, dtype=int)

    if not prefetch_tokens:
        for mutants, f, t in _iter_chunks():
            logits_mut = _infer_logits_batched(
                net,
                mutants,
                batch_size=int(mut_batch_size),
                amp=amp,
                tf32=tf32,
                clear_token_cache=clear_token_cache,
            )
            _accumulate(logits_mut, f, t)
        return sums, cnts

    q: Queue[object] = Queue(maxsize=max(1, int(prefetch_queue)))
    stop = object()
    errors: List[BaseException] = []

    def _producer():
        try:
            for muts, f, t in _iter_chunks():
                _prefill_backbone_token_cache(net, muts)
                q.put((muts, f, t))
        except BaseException as e:
            errors.append(e)
        finally:
            q.put(stop)

    th = Thread(target=_producer, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is stop:
            break
        muts, f, t = item  # type: ignore[misc]
        logits_mut = _infer_logits_batched(
            net,
            list(muts),
            batch_size=int(mut_batch_size),
            amp=amp,
            tf32=tf32,
            clear_token_cache=False,
        )
        _accumulate(logits_mut, f, t)
        if clear_token_cache:
            _evict_backbone_token_cache(net, list(muts))
    th.join()
    if errors:
        raise errors[0]
    if clear_token_cache:
        _clear_backbone_token_cache(net)
    return sums, cnts


def _stratified_mean(
    values: np.ndarray,  # (N,K,20)
    eligible: np.ndarray,  # (N,) bool
    strata: np.ndarray,  # (N,) int
    n_strata: int,
    min_stratum_n: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    eligible = np.asarray(eligible, dtype=bool)
    if not np.any(eligible):
        K = int(values.shape[1])
        return np.full((K, 20), np.nan, dtype=float), {"n_eligible": 0, "n_strata_used": 0}

    idx = np.where(eligible)[0]
    s_ids = np.asarray(strata, dtype=int)[idx]
    counts = np.bincount(s_ids, minlength=int(n_strata))
    used = np.where(counts >= int(min_stratum_n))[0]
    if used.size == 0:
        K = int(values.shape[1])
        return np.full((K, 20), np.nan, dtype=float), {"n_eligible": int(idx.size), "n_strata_used": 0}

    weights = counts[used].astype(float)
    weights = weights / max(1.0, float(weights.sum()))

    out = np.zeros((values.shape[1], 20), dtype=float)
    for w, sid in zip(weights, used.tolist()):
        in_s = idx[s_ids == sid]
        if in_s.size < int(min_stratum_n):
            continue
        m = np.nanmean(values[in_s], axis=0)  # (K,20)
        out += float(w) * m

    return out, {
        "n_eligible": int(idx.size),
        "n_strata_used": int(used.size),
        "min_stratum_n": int(min_stratum_n),
    }


def _bootstrap_ci(
    per_seq: np.ndarray,  # (N,K,20,20)
    present_from: np.ndarray,  # (N,20) bool
    strata: np.ndarray,  # (N,)
    n_strata: int,
    n_boot: int,
    seed: int,
    min_stratum_n: int,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    N, K, _, _ = per_seq.shape

    unc = np.full((n_boot, K, 20, 20), np.nan, dtype=float)
    ctl = np.full((n_boot, K, 20, 20), np.nan, dtype=float)

    for b in range(int(n_boot)):
        for f in range(20):
            eligible = np.where(present_from[:, f])[0]
            if eligible.size == 0:
                continue
            samp = rng.choice(eligible, size=eligible.size, replace=True)
            vals = per_seq[samp, :, f, :]  # (n,K,20)
            unc[b, :, f, :] = np.nanmean(vals, axis=0)
            ctl_row, _stats = _stratified_mean(
                values=vals,
                eligible=np.ones((vals.shape[0],), dtype=bool),
                strata=strata[samp],
                n_strata=n_strata,
                min_stratum_n=min_stratum_n,
            )
            ctl[b, :, f, :] = ctl_row

    lo = 2.5
    hi = 97.5
    return {
        "uncontrolled_lo": np.nanpercentile(unc, lo, axis=0),
        "uncontrolled_hi": np.nanpercentile(unc, hi, axis=0),
        "controlled_lo": np.nanpercentile(ctl, lo, axis=0),
        "controlled_hi": np.nanpercentile(ctl, hi, axis=0),
    }


def _intervenability(mat: np.ndarray) -> np.ndarray:
    K = int(mat.shape[0])
    out = np.full((K, 20), np.nan, dtype=float)
    for k in range(K):
        m = np.asarray(mat[k], dtype=float).copy()
        np.fill_diagonal(m, np.nan)
        out[k] = np.nanmean(np.abs(m), axis=1)
    return out


def _plot_heatmap(out_path: str, mat: np.ndarray, title: str, vmax: Optional[float] = None) -> None:
    if not HAVE_MPL or plt is None:
        return
    a = np.asarray(mat, dtype=float).copy()
    np.fill_diagonal(a, np.nan)
    if vmax is None or not np.isfinite(float(vmax)):
        v = np.nanpercentile(np.abs(a), 99.0)
        vmax = float(v) if np.isfinite(v) and v > 0 else 1.0
    fig = plt.figure(figsize=(7.2, 6.2))
    plt.imshow(a, cmap="coolwarm", vmin=-float(vmax), vmax=float(vmax), aspect="auto")
    plt.xticks(range(20), list(AA20), fontsize=9)
    plt.yticks(range(20), list(AA20), fontsize=9)
    plt.xlabel("to-AA")
    plt.ylabel("from-AA")
    plt.title(title)
    plt.colorbar(label="CSE (delta-logit)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_bar(out_path: str, x: Sequence[str], y: np.ndarray, title: str) -> None:
    if not HAVE_MPL or plt is None:
        return
    y = np.asarray(y, dtype=float)
    order = np.argsort(-np.nan_to_num(y, nan=-1e9))
    fig = plt.figure(figsize=(8.0, 3.6))
    plt.bar(np.arange(len(order)), y[order], color="#4C78A8")
    plt.xticks(np.arange(len(order)), [x[i] for i in order], fontsize=9)
    plt.ylabel("Intervenability  E[|CSE(from→to)|]")
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def _load_attn_dump_aa_scores(attn_jsonl: str) -> Optional[np.ndarray]:
    if not attn_jsonl or not os.path.isfile(attn_jsonl):
        return None
    num = np.zeros((20,), dtype=float)
    den = np.zeros((20,), dtype=float)
    with open(attn_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            tokens = r.get("tokens", None)
            attn = r.get("attn", None)
            if tokens is None or attn is None:
                continue
            try:
                attn_mat = np.asarray(attn, dtype=float)
            except Exception:
                continue
            if attn_mat.ndim == 1:
                attn_vec = attn_mat
            elif attn_mat.ndim == 2:
                attn_vec = np.nanmean(attn_mat, axis=0)
            else:
                attn_vec = np.nanmean(attn_mat.reshape(-1, attn_mat.shape[-1]), axis=0)
            L = min(len(tokens), int(attn_vec.size))
            for i in range(L):
                tok = str(tokens[i]).strip()
                j = AA_TO_IDX.get(tok, None)
                if j is None:
                    continue
                w = float(attn_vec[i])
                if not math.isfinite(w):
                    continue
                num[j] += w
                den[j] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / np.maximum(1.0, den)
    return out


def _autotune_mut_batch_size(
    *,
    net: Any,
    seq_len: int,
    seed: int,
    amp: str,
    tf32: bool,
    max_bs: int,
) -> int:
    """
    Try to find a large mutant inference batch size that fits in memory.
    Safe: only affects batching, not results.
    """
    import torch

    if seq_len <= 0:
        seq_len = 32

    rng = np.random.default_rng(int(seed))
    L = int(seq_len)
    if max_bs and int(max_bs) > 0:
        cap = int(max_bs)
    else:
        cap = 2048 if torch.cuda.is_available() else 256

    def _rand_seq(n: int) -> List[str]:
        arr = rng.integers(0, 20, size=(int(n), L), dtype=np.int64)
        return ["".join(AA20[j] for j in row.tolist()) for row in arr]

    best = 1
    bs = 16
    while bs <= cap:
        try:
            _infer_logits_batched(net, _rand_seq(bs), batch_size=bs, amp=amp, tf32=tf32, clear_token_cache=True)
            best = bs
            bs *= 2
        except RuntimeError as e:
            if _is_oom_error(e):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                break
            raise
    return int(best)


def _run_self_tests() -> None:
    rng = np.random.default_rng(0)
    B = 2000
    K = 3
    f = rng.integers(0, 20, size=B, dtype=np.int64)
    t = rng.integers(0, 20, size=B, dtype=np.int64)
    same = t == f
    t[same] = (t[same] + 1) % 20
    delta = rng.standard_normal((B, K)).astype(np.float64)

    sums_addat = np.zeros((20, 20, K), dtype=np.float64)
    cnts_addat = np.zeros((20, 20), dtype=np.int64)
    np.add.at(sums_addat, (f, t), delta)
    np.add.at(cnts_addat, (f, t), 1)

    sums_bc = np.zeros((20, 20, K), dtype=np.float64)
    cnts_bc = np.zeros((20, 20), dtype=np.int64)
    flat = f * 20 + t
    cnts_bc += np.bincount(flat, minlength=400).reshape(20, 20)
    for k in range(K):
        sums_bc[:, :, k] += np.bincount(flat, weights=delta[:, k], minlength=400).reshape(20, 20)

    if not np.array_equal(cnts_addat, cnts_bc):
        raise SystemExit("self_test failed: cnts mismatch")
    if not np.allclose(sums_addat, sums_bc, atol=1e-12, rtol=0.0):
        raise SystemExit("self_test failed: sums mismatch")


def _apply_auto_parallel(args: argparse.Namespace) -> None:
    """
    Pick safe parallelism defaults based on available resources.
    Does NOT enable mixed precision (numerics) automatically.
    """
    cpu = int(os.cpu_count() or 1)

    want_cuda = False
    try:
        import torch

        want_cuda = bool(torch.cuda.is_available())
        # If the saved config forces CPU, don't assume CUDA.
        try:
            cfg_path = os.path.join(str(args.model_dir), "train_cfg.json")
            if os.path.isfile(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                dev = str(d.get("device", "")).lower()
                if dev and ("cpu" in dev):
                    want_cuda = False
        except Exception:
            pass
    except Exception:
        want_cuda = False

    # Mutant inference batching: safe (should not change results)
    args.auto_mut_batch = True

    # CPU/GPU overlap only helps when GPU is used.
    if want_cuda:
        args.prefetch_tokens = True
        args.prefetch_queue = max(int(getattr(args, "prefetch_queue", 2) or 2), 1)
        if str(getattr(args, "tokenizers_parallelism", "auto")).lower() == "auto":
            args.tokenizers_parallelism = "on"
        # cap tokenizer threads to avoid oversubscription
        if "RAYON_NUM_THREADS" not in os.environ:
            os.environ["RAYON_NUM_THREADS"] = str(max(1, min(8, cpu // 2)))
        # avoid overriding user explicit torch thread settings
        if int(getattr(args, "cpu_threads", 0) or 0) <= 0:
            args.cpu_threads = max(1, min(8, cpu // 2))
        return

    # CPU-only: keep prefetch off (no GPU overlap), but set sensible CPU threads if requested
    if str(getattr(args, "tokenizers_parallelism", "auto")).lower() == "auto":
        args.tokenizers_parallelism = "on"
    if int(getattr(args, "cpu_threads", 0) or 0) <= 0:
        args.cpu_threads = max(1, min(16, cpu))


def _detect_visible_gpus() -> List[str]:
    env = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if env is not None and env.strip() != "":
        ids = [x.strip() for x in env.split(",") if x.strip() != ""]
        return ids
    # try nvidia-smi
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            lines = [ln for ln in (r.stdout or "").splitlines() if ln.strip().startswith("GPU")]
            if lines:
                # use indices 0..n-1
                return [str(i) for i in range(len(lines))]
    except Exception:
        pass
    # try torch
    try:
        import torch

        n = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        return [str(i) for i in range(n)]
    except Exception:
        return []


def _argv_remove_flag(argv: List[str], flag: str) -> List[str]:
    out: List[str] = []
    for i, a in enumerate(argv):
        if a == flag:
            continue
        if a.startswith(flag + "="):
            continue
        out.append(a)
    return out


def _argv_remove_kv(argv: List[str], keys: Sequence[str]) -> List[str]:
    keys_set = set(keys)
    out: List[str] = []
    skip_next = False
    for a in argv:
        if skip_next:
            skip_next = False
            continue
        key = a.split("=", 1)[0]
        if key in keys_set:
            if "=" not in a:
                skip_next = True
            continue
        out.append(a)
    return out


def _auto_launch(argv: List[str]) -> int:
    gpus = _detect_visible_gpus()
    n_gpu = int(len(gpus))
    cpu = int(os.cpu_count() or 1)
    if n_gpu <= 1:
        return 1  # signal: fall back to in-process run

    base = list(argv)
    base = _argv_remove_flag(base, "--auto_launch")
    base = _argv_remove_kv(base, ["--launch"])
    base = _argv_remove_flag(base, "--finalize_only")
    base = _argv_remove_kv(base, ["--num_shards", "--shard_id"])
    # ensure cache + resume for shared out_dir merging
    if "--cache" not in base:
        base.append("--cache")
    if "--resume" not in base:
        base.append("--resume")
    if "--accel" not in base and not any(a.startswith("--accel=") for a in base):
        base += ["--accel", "safe"]

    # aggregation=random needs per-seq RNG for multi-process correctness
    if "--aggregation" in base:
        try:
            idx = base.index("--aggregation")
            agg = base[idx + 1].strip().lower()
        except Exception:
            agg = ""
    else:
        agg = ""
    if agg == "random" and "--random_rng" not in base and not any(a.startswith("--random_rng=") for a in base):
        base += ["--random_rng", "per_seq"]

    procs: List[subprocess.Popen] = []
    try:
        for i in range(n_gpu):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpus[i])
            per = max(1, cpu // n_gpu)
            child = list(base)
            child += ["--num_shards", str(n_gpu), "--shard_id", str(i)]
            if "--cpu_threads" not in child and not any(a.startswith("--cpu_threads=") for a in child):
                child += ["--cpu_threads", str(per)]
            env.setdefault("OMP_NUM_THREADS", str(per))
            env.setdefault("MKL_NUM_THREADS", str(per))
            env.setdefault("RAYON_NUM_THREADS", str(max(1, min(8, per))))
            procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)] + child, env=env))

        codes = [p.wait() for p in procs]
        if any(c != 0 for c in codes):
            return 2

        # finalize on CPU
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        fin = list(base)
        if "--finalize_only" not in fin:
            fin.append("--finalize_only")
        fin += ["--num_shards", str(n_gpu), "--shard_id", "0"]
        return subprocess.run([sys.executable, os.path.abspath(__file__)] + fin, env=env).returncode
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass

def _cache_dir_from_args(args: argparse.Namespace) -> str:
    if getattr(args, "cache_dir", None):
        return str(args.cache_dir)
    return str(args.out_dir)


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _atomic_write_npz(path: str, **arrays: Any) -> None:
    tmp = f"{path}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _cleanup_cache_files(cache_dir: str, num_shards: int) -> None:
    files = [
        ".ism_cache_meta.json",
        ".ism_cache_rng_state.npy",
        ".ism_cache_per_seq.npy",
        ".ism_cache_present_from.npy",
        ".ism_cache_done.npy",
        ".ism_cache_progress.json",
        ".ism_cache_init.lock",
    ]
    for i in range(max(1, int(num_shards))):
        files.append(f".ism_cache_progress_{i}.json")
    for name in files:
        p = os.path.join(cache_dir, name)
        try:
            if os.path.isfile(p):
                os.remove(p)
        except Exception:
            pass


def _compute_cse_outputs(
    *,
    per_seq: np.ndarray,
    present_from: np.ndarray,
    strata: np.ndarray,
    n_strata: int,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
    K = int(per_seq.shape[1])
    uncontrolled = np.full((K, 20, 20), np.nan, dtype=float)
    controlled = np.full((K, 20, 20), np.nan, dtype=float)
    control_stats: Dict[str, Any] = {}

    for f in range(20):
        eligible = np.asarray(present_from[:, f], dtype=bool)
        if not np.any(eligible):
            continue
        vals = per_seq[eligible, :, f, :]  # (n,K,20)
        uncontrolled[:, f, :] = np.nanmean(vals, axis=0)
        if str(args.control).lower() == "stratify":
            ctl_row, stats = _stratified_mean(
                values=vals,
                eligible=np.ones((vals.shape[0],), dtype=bool),
                strata=strata[eligible],
                n_strata=n_strata,
                min_stratum_n=int(args.min_stratum_n),
            )
            controlled[:, f, :] = ctl_row
            control_stats[AA20[f]] = stats
        else:
            controlled[:, f, :] = uncontrolled[:, f, :]

    interven_unc = _intervenability(uncontrolled)
    interven_ctl = _intervenability(controlled)

    ci: Optional[Dict[str, np.ndarray]] = None
    if int(args.bootstrap) > 0:
        ci = _bootstrap_ci(
            per_seq=per_seq.astype(float),
            present_from=present_from,
            strata=strata,
            n_strata=n_strata,
            n_boot=int(args.bootstrap),
            seed=int(args.seed),
            min_stratum_n=int(args.min_stratum_n),
        )

    return uncontrolled, controlled, interven_unc, interven_ctl, ci, control_stats


def _write_cse_results(
    *,
    out_dir: str,
    tasks: List[str],
    multitask_mode: str,
    temperature: float,
    args: argparse.Namespace,
    per_seq: np.ndarray,
    present_from: np.ndarray,
    strata: np.ndarray,
    n_strata: int,
    complete: bool,
    done_count: int,
    write_npz: bool,
    allow_bootstrap: bool,
) -> None:
    args2 = args
    if not allow_bootstrap:
        # shallow clone for toggling bootstrap without mutating caller
        args2 = argparse.Namespace(**vars(args))
        args2.bootstrap = 0

    uncontrolled, controlled, interven_unc, interven_ctl, ci, control_stats = _compute_cse_outputs(
        per_seq=per_seq,
        present_from=present_from,
        strata=strata,
        n_strata=n_strata,
        args=args2,
    )

    payload: Dict[str, Any] = {
        "aa20": AA20,
        "tasks": tasks,
        "n_sequences": int(per_seq.shape[0]),
        "multitask_mode": str(multitask_mode),
        "aggregation": str(args.aggregation),
        "random_repeats": int(args.random_repeats) if str(args.aggregation).lower() == "random" else 0,
        "temperature": float(temperature),
        "control": str(args.control),
        "progress": {"complete": bool(complete), "done_count": int(done_count), "timestamp": float(time.time())},
        "strata": {
            "l_bin": int(args.l_bin),
            "q_bin": float(args.q_bin),
            "h_bin": float(args.h_bin),
            "h_weight": float(args.h_weight),
            "n_strata": int(n_strata),
            "min_stratum_n": int(args.min_stratum_n),
            "per_from_stats": control_stats,
        },
        "uncontrolled": uncontrolled.tolist(),
        "controlled": controlled.tolist(),
        "intervenability_uncontrolled": interven_unc.tolist(),
        "intervenability_controlled": interven_ctl.tolist(),
        "n_with_from": {AA20[i]: int(np.asarray(present_from[:, i], dtype=bool).sum()) for i in range(20)},
        "attn_vs_intervenability": {},
    }

    if ci is not None:
        payload["ci95"] = {k: v.tolist() for k, v in ci.items()}

    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "cse_results.json")
    _atomic_write_json(out_json, payload)

    if write_npz:
        out_npz = os.path.join(out_dir, "cse_results.npz")
        arrays: Dict[str, Any] = {
            "aa20": np.array(list(AA20)),
            "tasks": np.array(tasks),
            "present_from": np.asarray(present_from, dtype=bool),
            "strata": np.asarray(strata, dtype=int),
            "uncontrolled": uncontrolled,
            "controlled": controlled,
            "intervenability_uncontrolled": interven_unc,
            "intervenability_controlled": interven_ctl,
            "done_count": np.array([int(done_count)], dtype=np.int64),
            "complete": np.array([1 if complete else 0], dtype=np.int8),
        }
        if complete:
            arrays["per_seq"] = np.asarray(per_seq, dtype=np.float32)
        if ci is not None:
            for k, v in ci.items():
                arrays[k] = v
        _atomic_write_npz(out_npz, **arrays)


def _done_prefix_len(done: np.ndarray) -> int:
    done_b = np.asarray(done, dtype=bool)
    if done_b.size == 0:
        return 0
    first_false = np.where(~done_b)[0]
    if first_false.size == 0:
        return int(done_b.size)
    p = int(first_false[0])
    if np.any(done_b[p + 1 :]):
        raise SystemExit("Cannot resume RNG stream with holes in cache. Use --random_rng per_seq or delete cache.")
    return p


@dataclass
class _ISMCache:
    cache_dir: str
    meta_path: str
    rng_state_path: str
    per_seq: np.memmap
    present_from: np.memmap
    done: np.memmap
    progress_path: str


def _open_existing_cache(args: argparse.Namespace) -> _ISMCache:
    cache_dir = _cache_dir_from_args(args)
    meta_path = os.path.join(cache_dir, ".ism_cache_meta.json")
    rng_state_path = os.path.join(cache_dir, ".ism_cache_rng_state.npy")
    per_seq_path = os.path.join(cache_dir, ".ism_cache_per_seq.npy")
    present_path = os.path.join(cache_dir, ".ism_cache_present_from.npy")
    done_path = os.path.join(cache_dir, ".ism_cache_done.npy")
    if not (os.path.isfile(meta_path) and os.path.isfile(per_seq_path) and os.path.isfile(done_path)):
        raise SystemExit(f"Cache not found in out_dir: {cache_dir} (missing .ism_cache_* files).")
    per_seq = np.lib.format.open_memmap(per_seq_path, mode="r+")
    present_from = (
        np.lib.format.open_memmap(present_path, mode="r+")
        if os.path.isfile(present_path)
        else np.lib.format.open_memmap(present_path, mode="w+", dtype=bool, shape=(int(per_seq.shape[0]), 20))
    )
    done = np.lib.format.open_memmap(done_path, mode="r+")
    return _ISMCache(
        cache_dir=cache_dir,
        meta_path=meta_path,
        rng_state_path=rng_state_path,
        per_seq=per_seq,
        present_from=present_from,
        done=done,
        progress_path=os.path.join(cache_dir, ".ism_cache_progress.json"),
    )


def _open_or_create_cache(
    *,
    args: argparse.Namespace,
    N: int,
    K: int,
    tasks: List[str],
    temperature: float,
    multitask_mode: str,
    checkpoint_path: str,
) -> Optional[_ISMCache]:
    use_cache = bool(getattr(args, "cache", False) or getattr(args, "resume", False))
    if not use_cache:
        return None

    cache_dir = _cache_dir_from_args(args)
    meta_path = os.path.join(cache_dir, ".ism_cache_meta.json")
    rng_state_path = os.path.join(cache_dir, ".ism_cache_rng_state.npy")

    per_seq_path = os.path.join(cache_dir, ".ism_cache_per_seq.npy")
    present_path = os.path.join(cache_dir, ".ism_cache_present_from.npy")
    done_path = os.path.join(cache_dir, ".ism_cache_done.npy")
    progress_path = os.path.join(cache_dir, ".ism_cache_progress.json")
    init_lock_path = os.path.join(cache_dir, ".ism_cache_init.lock")

    def _write_meta() -> None:
        m = {
            "version": 1,
            "model_dir": str(args.model_dir),
            "checkpoint_path": str(checkpoint_path),
            "jsonl": str(args.jsonl),
            "jsonl_stat": {
                "size": int(os.path.getsize(str(args.jsonl))) if os.path.isfile(str(args.jsonl)) else -1,
                "mtime": float(os.path.getmtime(str(args.jsonl))) if os.path.isfile(str(args.jsonl)) else -1.0,
            },
            "n_sequences": int(N),
            "n_tasks": int(K),
            "tasks": list(tasks),
            "multitask_mode": str(multitask_mode),
            "temperature": float(temperature),
            "aggregation": str(args.aggregation),
            "random_repeats": int(args.random_repeats) if str(args.aggregation).lower() == "random" else 0,
            "max_seqs": int(args.max_seqs),
            "sample_seqs": int(getattr(args, "sample_seqs", 0) or 0),
            "sample_mode": str(getattr(args, "sample_mode", "random") or "random"),
            "seed": int(args.seed),
            "control": str(args.control),
            "l_bin": int(args.l_bin),
            "q_bin": float(args.q_bin),
            "h_bin": float(args.h_bin),
            "h_weight": float(args.h_weight),
            "min_stratum_n": int(args.min_stratum_n),
        }
        _atomic_write_json(meta_path, m)

    if bool(getattr(args, "resume", False)) and os.path.isfile(meta_path) and os.path.isfile(per_seq_path) and os.path.isfile(done_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("n_sequences", -1)) != int(N) or int(meta.get("n_tasks", -1)) != int(K):
            raise SystemExit("Cache shape mismatch (N/K). Delete cache dir and rerun.")
        if str(meta.get("jsonl", "")) != str(args.jsonl) or str(meta.get("model_dir", "")) != str(args.model_dir):
            raise SystemExit("Cache input mismatch (model_dir/jsonl). Delete cache dir and rerun.")
        if float(meta.get("temperature", -1.0)) != float(temperature) or str(meta.get("aggregation", "")) != str(args.aggregation):
            raise SystemExit("Cache config mismatch (temperature/aggregation). Delete cache dir and rerun.")
        if int(meta.get("random_repeats", 0)) != (int(args.random_repeats) if str(args.aggregation).lower() == "random" else 0):
            raise SystemExit("Cache config mismatch (random_repeats). Delete cache dir and rerun.")
        if "control" in meta and str(meta.get("control")) != str(args.control):
            raise SystemExit("Cache config mismatch (control). Delete cache dir and rerun.")
        for k in ["l_bin", "q_bin", "h_bin", "h_weight", "min_stratum_n"]:
            if k in meta:
                if str(meta.get(k)) != str(getattr(args, k)):
                    raise SystemExit(f"Cache config mismatch ({k}). Delete cache dir and rerun.")
        for k in ["max_seqs", "sample_seqs", "sample_mode"]:
            if k in meta:
                if str(meta.get(k)) != str(getattr(args, k)):
                    raise SystemExit(f"Cache config mismatch ({k}). Delete cache dir and rerun.")

        per_seq = np.lib.format.open_memmap(per_seq_path, mode="r+")
        present_from = (
            np.lib.format.open_memmap(present_path, mode="r+")
            if os.path.isfile(present_path)
            else np.lib.format.open_memmap(present_path, mode="w+", dtype=bool, shape=(N, 20))
        )
        done = np.lib.format.open_memmap(done_path, mode="r+")
        return _ISMCache(
            cache_dir=cache_dir,
            meta_path=meta_path,
            rng_state_path=rng_state_path,
            per_seq=per_seq,
            present_from=present_from,
            done=done,
            progress_path=progress_path,
        )

    # fresh cache (multi-process safe via lock)
    try:
        fd = os.open(init_lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        acquired = True
    except FileExistsError:
        acquired = False

    if acquired:
        try:
            per_seq = np.lib.format.open_memmap(per_seq_path, mode="w+", dtype=np.float32, shape=(N, K, 20, 20))
            per_seq[:] = np.nan
            present_from = np.lib.format.open_memmap(present_path, mode="w+", dtype=bool, shape=(N, 20))
            present_from[:] = False
            done = np.lib.format.open_memmap(done_path, mode="w+", dtype=bool, shape=(N,))
            done[:] = False
            _write_meta()
        finally:
            try:
                os.remove(init_lock_path)
            except Exception:
                pass
        return _ISMCache(
            cache_dir=cache_dir,
            meta_path=meta_path,
            rng_state_path=rng_state_path,
            per_seq=per_seq,
            present_from=present_from,
            done=done,
            progress_path=progress_path,
        )

    # wait for another process to finish init
    t0 = time.time()
    while time.time() - t0 < 120.0:
        if os.path.isfile(meta_path) and os.path.isfile(per_seq_path) and os.path.isfile(done_path):
            per_seq = np.lib.format.open_memmap(per_seq_path, mode="r+")
            present_from = (
                np.lib.format.open_memmap(present_path, mode="r+")
                if os.path.isfile(present_path)
                else np.lib.format.open_memmap(present_path, mode="w+", dtype=bool, shape=(N, 20))
            )
            done = np.lib.format.open_memmap(done_path, mode="r+")
            return _ISMCache(
                cache_dir=cache_dir,
                meta_path=meta_path,
                rng_state_path=rng_state_path,
                per_seq=per_seq,
                present_from=present_from,
                done=done,
                progress_path=progress_path,
            )
        time.sleep(0.2)
    raise SystemExit("Timed out waiting for cache initialization lock; delete .ism_cache_init.lock and retry.")

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", type=str, default=None)
    p.add_argument("--jsonl", type=str, default=None, help="Input split JSONL (single-task or multitask).")
    p.add_argument("--out_dir", type=str, default=None)
    p.add_argument("--self_test", action="store_true", default=False, help="Run numpy-only self tests and exit.")
    p.add_argument(
        "--accel",
        type=str,
        default="off",
        choices=["off", "safe", "fast"],
        help="Acceleration preset: safe (no numeric change), fast (may slightly change numerics).",
    )
    p.add_argument(
        "--launch",
        type=str,
        default="off",
        choices=["off", "auto"],
        help="Launch preset: auto spawns one process per visible GPU and finalizes automatically.",
    )
    p.add_argument("--auto_parallel", action="store_true", default=False, help="(legacy) Alias for --accel safe.")
    p.add_argument("--auto_launch", action="store_true", default=False, help="(legacy) Alias for --launch auto.")
    p.add_argument("--finalize_only", action="store_true", default=False, help="Skip ISM; only aggregate outputs from cache.")
    p.add_argument("--cache", action="store_true", default=False, help="Write incremental per-sequence cache to disk.")
    p.add_argument("--resume", action="store_true", default=False, help="Resume from an existing cache (implies --cache).")
    p.add_argument("--cache_dir", type=str, default=None, help="Cache directory (default: out_dir).")
    p.add_argument("--cache_every", type=int, default=5, help="How often (sequences) to flush cache metadata/state.")
    p.add_argument("--partial_every_sec", type=float, default=0.0, help="Write partial cse_results.* every N seconds (0 disables).")
    p.add_argument("--partial_every_seqs", type=int, default=0, help="Write partial cse_results.* every N sequences (0 disables).")
    p.add_argument("--partial_npz", action="store_true", default=False, help="Also write cse_results.npz on partial updates (can be expensive).")
    p.add_argument("--partial_bootstrap", action="store_true", default=False, help="Also compute bootstrap CI on partial updates (expensive).")
    p.add_argument("--cleanup_cache", action="store_true", default=False, help="Delete .ism_cache_* files after a successful full run.")
    p.add_argument("--num_shards", type=int, default=1, help="For multi-GPU: total number of shards/workers.")
    p.add_argument("--shard_id", type=int, default=0, help="For multi-GPU: this worker shard id in [0, num_shards).")

    p.add_argument("--multitask_mode", type=str, default=None, choices=[None, "none", "joint"])
    p.add_argument("--task_names", type=str, default="hemo,nf,sol")

    p.add_argument("--max_seqs", type=int, default=0, help="Optional cap on number of sequences (first N).")
    p.add_argument("--sample_seqs", type=int, default=0, help="Sample N sequences (0 disables).")
    p.add_argument("--sample_mode", type=str, default="random", choices=["random", "first"], help="How to pick sample_seqs.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=32, help="Unused (kept for symmetry with other scripts).")
    p.add_argument("--mut_batch_size", type=int, default=64, help="Mutant inference batch size (0 enables auto).")
    p.add_argument("--auto_mut_batch", action="store_true", default=False, help="(advanced) Auto-tune mut_batch_size (safe).")
    p.add_argument("--mut_batch_max", type=int, default=0, help="Optional cap for auto mut_batch_size (0 disables).")
    p.add_argument("--prefetch_tokens", action="store_true", default=False, help="CPU thread pre-tokenizes next mutant batch to overlap with GPU.")
    p.add_argument("--prefetch_queue", type=int, default=2, help="How many prefetched mutant batches to buffer.")
    p.add_argument("--tokenizers_parallelism", type=str, default="auto", choices=["auto", "on", "off"])
    p.add_argument("--cpu_threads", type=int, default=0, help="torch.set_num_threads (0 keeps default).")

    p.add_argument(
        "--amp",
        type=str,
        default="off",
        choices=["off", "auto", "bf16", "fp16"],
        help="Autocast for faster inference (may slightly change numerics).",
    )
    p.add_argument("--tf32", action="store_true", default=False, help="Enable TF32 matmul on CUDA (may slightly change numerics).")
    p.add_argument("--fast", action="store_true", default=False, help="(legacy) Alias for --accel fast.")

    p.add_argument(
        "--aggregation",
        type=str,
        default="mean",
        choices=["mean", "random"],
        help="How to handle multiple occurrences of the same from-AA in one sequence.",
    )
    p.add_argument("--random_repeats", type=int, default=100, help="For aggregation=random: repeats per sequence (R).")
    p.add_argument("--random_rng", type=str, default="stream", choices=["stream", "per_seq"], help="RNG mode for aggregation=random.")

    p.add_argument("--calib_json", type=str, default=None, help="Optional calib.json (temperature scaling).")
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Override temperature; 0 means read from calib.json if present else 1.",
    )

    p.add_argument("--control", type=str, default="stratify", choices=["none", "stratify"])
    p.add_argument("--l_bin", type=int, default=25, help="Length bin width for stratification.")
    p.add_argument("--q_bin", type=float, default=1.0, help="Net charge bin width for stratification.")
    p.add_argument("--h_bin", type=float, default=0.05, help="Hydrophobic fraction bin width for stratification.")
    p.add_argument("--h_weight", type=float, default=0.1, help="Weight of Histidine in net charge.")
    p.add_argument("--min_stratum_n", type=int, default=5, help="Minimum sequences per stratum to use.")

    p.add_argument("--bootstrap", type=int, default=0, help="Bootstrap replicates over sequences (0 disables).")
    p.add_argument("--no_plots", action="store_true", default=False)
    p.add_argument("--plot_vmax", type=float, default=0.0, help="Heatmap vmax; 0 uses auto 99%%.")

    p.add_argument(
        "--attn_dump_jsonl",
        type=str,
        default=None,
        help="Optional attention dump JSONL for attention-vs-CSE correlation statistics.",
    )
    p.add_argument(
        "--clear_token_cache",
        action="store_true",
        default=True,
        help="Clear backbone token cache after each sequence (avoids memory blow-up for ISM).",
    )
    p.add_argument("--keep_token_cache", action="store_true", default=False, help="Do not clear backbone token cache.")
    return p


def main() -> int:
    args = build_argparser().parse_args()
    if bool(args.self_test):
        _run_self_tests()
        return 0

    if bool(getattr(args, "auto_launch", False)):
        args.launch = "auto"
    if bool(getattr(args, "auto_parallel", False)) and str(args.accel).lower() == "off":
        args.accel = "safe"
    if bool(getattr(args, "auto_mut_batch", False)) and str(args.accel).lower() == "off":
        args.accel = "safe"
    if bool(getattr(args, "fast", False)):
        args.accel = "fast"

    if str(getattr(args, "launch", "off")).lower() == "auto" and not bool(getattr(args, "finalize_only", False)):
        rc = _auto_launch(sys.argv[1:])
        if rc != 1:
            return int(rc)
        # single-GPU/CPU fallback: still apply presets and keep caching enabled for resume
        args.cache = True
        args.resume = True
        if str(args.accel).lower() == "off":
            args.accel = "safe"

    if not args.model_dir or not args.jsonl or not args.out_dir:
        raise SystemExit("Missing required args: --model_dir, --jsonl, --out_dir (omit only when using --self_test).")

    if bool(getattr(args, "resume", False)):
        args.cache = True

    task_names = [s.strip() for s in str(args.task_names).split(",") if s.strip()]
    if not task_names:
        task_names = ["hemo", "nf", "sol"]

    rng = np.random.default_rng(int(args.seed))

    multitask_mode = args.multitask_mode
    if multitask_mode is None:
        if bool(getattr(args, "finalize_only", False)):
            try:
                with open(os.path.join(_cache_dir_from_args(args), ".ism_cache_meta.json"), "r", encoding="utf-8") as f:
                    meta = json.load(f)
                multitask_mode = meta.get("multitask_mode", None)
            except Exception:
                multitask_mode = None
        else:
            try:
                with open(os.path.join(str(args.model_dir), "train_cfg.json"), "r", encoding="utf-8") as f:
                    cfg_d = json.load(f)
                multitask_mode = cfg_d.get("multitask_mode", None)
            except Exception:
                multitask_mode = None
    multitask_mode = str((multitask_mode or "none")).strip().lower()

    seqs = _load_sequences_any(args.jsonl, multitask_mode=multitask_mode, task_names=task_names)
    if int(getattr(args, "sample_seqs", 0) or 0) > 0 and int(args.max_seqs) > 0:
        raise SystemExit("Use only one of --sample_seqs or --max_seqs.")
    sample_n = int(getattr(args, "sample_seqs", 0) or 0)
    if sample_n > 0:
        if sample_n > len(seqs):
            raise SystemExit(f"--sample_seqs={sample_n} exceeds dataset size {len(seqs)}.")
        mode = str(getattr(args, "sample_mode", "random") or "random").lower()
        if mode == "first":
            seqs = seqs[:sample_n]
        else:
            idx = rng.choice(len(seqs), size=sample_n, replace=False)
            idx.sort()
            seqs = [seqs[int(i)] for i in idx.tolist()]
    elif int(args.max_seqs) > 0:
        seqs = seqs[: int(args.max_seqs)]
    if not seqs:
        raise SystemExit("No sequences loaded.")

    T = float(args.temperature) if float(args.temperature) > 0 else _read_calib_temperature(args.model_dir, args.calib_json)
    T = max(T, 1e-3)

    confs, n_strata = _make_strata(
        seqs,
        l_bin=int(args.l_bin),
        q_bin=float(args.q_bin),
        h_bin=float(args.h_bin),
        h_weight=float(args.h_weight),
        include_termini=False,
    )
    strata = np.asarray([c.stratum for c in confs], dtype=int)

    if bool(getattr(args, "finalize_only", False)):
        if str(args.tokenizers_parallelism).lower() == "on":
            os.environ["TOKENIZERS_PARALLELISM"] = "true"
        elif str(args.tokenizers_parallelism).lower() == "off":
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
        cache = _open_existing_cache(args)
        if not bool(np.all(np.asarray(cache.done, dtype=bool))):
            raise SystemExit("Cache incomplete; finish all shards then rerun with --finalize_only.")
        per_seq = cache.per_seq
        present_from = cache.present_from
        N = int(len(seqs))
        if int(per_seq.shape[0]) != N:
            raise SystemExit("Cache N mismatch with loaded sequences.")
        K = int(per_seq.shape[1])
        try:
            with open(cache.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
        tasks = list(meta.get("tasks", [f"task{k}" for k in range(K)]))
        multitask_mode = str(meta.get("multitask_mode", multitask_mode) or multitask_mode)
        T = float(meta.get("temperature", T))
    else:
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError as e:
            raise SystemExit("Missing runtime dependency: torch. Install torch (and usually transformers) and rerun.") from e

        accel = str(getattr(args, "accel", "off")).strip().lower()
        if accel == "safe":
            _apply_auto_parallel(args)
        elif accel == "fast":
            _apply_auto_parallel(args)
            if str(getattr(args, "amp", "off")).strip().lower() == "off":
                args.amp = "auto"
            if not bool(getattr(args, "tf32", False)):
                args.tf32 = True

        if str(args.tokenizers_parallelism).lower() == "on":
            os.environ["TOKENIZERS_PARALLELISM"] = "true"
        elif str(args.tokenizers_parallelism).lower() == "off":
            os.environ["TOKENIZERS_PARALLELISM"] = "false"

        if int(args.cpu_threads) > 0:
            torch.set_num_threads(int(args.cpu_threads))
            try:
                torch.set_num_interop_threads(int(args.cpu_threads))
            except Exception:
                pass

        from gqp.io.checkpoint import load_checkpoint

        net, cfg, _ = load_checkpoint(args.model_dir, prefer_best=True)
        try:
            net.eval()
        except Exception:
            pass

        if args.multitask_mode is None:
            multitask_mode = str(getattr(cfg, "multitask_mode", multitask_mode) or multitask_mode)

        base_logits = _infer_logits_batched(
            net,
            [seqs[0]],
            batch_size=1,
            amp=str(args.amp),
            tf32=bool(args.tf32),
            clear_token_cache=bool(args.clear_token_cache) and (not bool(args.keep_token_cache)),
        )[0]
        K = int(base_logits.shape[0])
        if multitask_mode == "joint" and K == len(task_names):
            tasks = list(task_names)
        elif multitask_mode == "joint" and getattr(cfg, "task_names", None) and len(getattr(cfg, "task_names")) == K:
            tasks = list(getattr(cfg, "task_names"))
        elif K == 1:
            tasks = [os.path.basename(os.path.dirname(os.path.abspath(args.jsonl))) or "task"]
        else:
            tasks = [f"task{k}" for k in range(K)]

        N = len(seqs)
        os.makedirs(args.out_dir, exist_ok=True)
        ckpt_path = str(getattr(cfg, "_checkpoint_path", "")) or os.path.join(str(args.model_dir), "gqp_model.pt")
        cache = _open_or_create_cache(
            args=args,
            N=N,
            K=K,
            tasks=tasks,
            temperature=T,
            multitask_mode=multitask_mode,
            checkpoint_path=ckpt_path,
        )

        num_shards = max(1, int(getattr(args, "num_shards", 1) or 1))
        shard_id = int(getattr(args, "shard_id", 0) or 0)
        if shard_id < 0 or shard_id >= num_shards:
            raise SystemExit(f"--shard_id must be in [0,{num_shards})")
        if num_shards > 1 and cache is None:
            raise SystemExit("Multi-shard mode requires --cache/--resume to merge results into a single out_dir.")

        if cache is not None:
            per_seq = cache.per_seq
            present_from = cache.present_from
            done = np.asarray(cache.done, dtype=bool)
            cache.progress_path = os.path.join(cache.cache_dir, f".ism_cache_progress_{shard_id}.json")
        else:
            per_seq = np.full((N, K, 20, 20), np.nan, dtype=np.float32)
            present_from = np.zeros((N, 20), dtype=bool)
            done = np.zeros((N,), dtype=bool)

        if str(args.aggregation).lower() == "random" and str(getattr(args, "random_rng", "stream")).lower() == "stream":
            if num_shards > 1:
                raise SystemExit("aggregation=random with --num_shards>1 requires --random_rng per_seq.")
            if cache is not None and bool(getattr(args, "resume", False)) and np.any(done):
                start_index = _done_prefix_len(done)
                if os.path.isfile(cache.rng_state_path):
                    state = np.load(cache.rng_state_path, allow_pickle=True).item()
                    rng = np.random.default_rng(int(args.seed))
                    rng.bit_generator.state = state
                indices: Iterable[int] = range(int(start_index), N)
            else:
                indices = range(0, N)
        else:
            shard_mask = (np.arange(N, dtype=np.int64) % int(num_shards)) == int(shard_id)
            todo = shard_mask & (~done)
            indices = np.where(todo)[0].tolist()

        iterator: Iterable[int] = indices
        if HAVE_TQDM and tqdm is not None:
            total = len(indices) if not isinstance(indices, range) else int(N - indices.start)
            iterator = tqdm(indices, desc=f"ISM[{shard_id}/{num_shards}]", total=total)

        clear_cache = bool(args.clear_token_cache) and (not bool(args.keep_token_cache))
        mut_bs = int(args.mut_batch_size)
        if mut_bs <= 0 or bool(args.auto_mut_batch):
            mut_bs = _autotune_mut_batch_size(
                net=net,
                seq_len=len(seqs[0]),
                seed=int(args.seed),
                amp=str(args.amp),
                tf32=bool(args.tf32),
                max_bs=int(args.mut_batch_max),
            )
        mut_bs = max(1, int(mut_bs))

        def _per_seq_seed(base_seed: int, si: int) -> int:
            return int((int(base_seed) * 1000003 + int(si) * 9176 + 0x9E3779B9) & 0xFFFFFFFF)

        for si in iterator:
            seq = seqs[si]
            present = _seq_from_presence(seq)
            present_from[si] = present

            if str(args.aggregation).lower() == "random":
                local_rng = rng
                if str(getattr(args, "random_rng", "stream")).lower() == "per_seq":
                    local_rng = np.random.default_rng(_per_seq_seed(int(args.seed), int(si)))
                sums, cnts = _ism_randompos_effects_for_seq(
                    net=net,
                    seq=seq,
                    temperature=T,
                    mut_batch_size=mut_bs,
                    amp=str(args.amp),
                    tf32=bool(args.tf32),
                    clear_token_cache=clear_cache,
                    rng=local_rng,
                    repeats=int(args.random_repeats),
                    prefetch_tokens=bool(args.prefetch_tokens),
                    prefetch_queue=int(args.prefetch_queue),
                )
            else:
                sums, cnts = _ism_mean_effects_for_seq(
                    net=net,
                    seq=seq,
                    temperature=T,
                    mut_batch_size=mut_bs,
                    amp=str(args.amp),
                    tf32=bool(args.tf32),
                    clear_token_cache=clear_cache,
                    prefetch_tokens=bool(args.prefetch_tokens),
                    prefetch_queue=int(args.prefetch_queue),
                )

            with np.errstate(invalid="ignore", divide="ignore"):
                means = sums / np.maximum(1, cnts)[:, :, None]  # (20,20,K)
            means = np.transpose(means, (2, 0, 1))  # (K,20,20)
            for k in range(K):
                np.fill_diagonal(means[k], np.nan)
            for f in range(20):
                if not present[f]:
                    means[:, f, :] = np.nan
            per_seq[si] = means.astype(np.float32, copy=False)

            if cache is not None:
                cache.done[si] = True
                if (si + 1) % max(1, int(args.cache_every)) == 0 or (si + 1) == N:
                    try:
                        cache.per_seq.flush()
                        cache.present_from.flush()
                        cache.done.flush()
                    except Exception:
                        pass
                    if str(args.aggregation).lower() == "random" and str(getattr(args, "random_rng", "stream")).lower() == "stream":
                        try:
                            np.save(cache.rng_state_path, rng.bit_generator.state, allow_pickle=True)
                        except Exception:
                            pass
                    try:
                        done_count = int(np.asarray(cache.done, dtype=bool).sum())
                        _atomic_write_json(
                            cache.progress_path,
                            {
                                "done_count": done_count,
                                "n_sequences": int(N),
                                "num_shards": int(num_shards),
                                "shard_id": int(shard_id),
                            },
                        )
                    except Exception:
                        pass

            if clear_cache:
                try:
                    _clear_backbone_token_cache(net)
                except Exception:
                    pass

            # periodic partial outputs (shard 0 only to avoid write races)
            if (float(getattr(args, "partial_every_sec", 0.0) or 0.0) > 0.0 or int(getattr(args, "partial_every_seqs", 0) or 0) > 0) and cache is not None:
                if int(shard_id) == 0:
                    if not hasattr(args, "_partial_last_t"):
                        setattr(args, "_partial_last_t", float(time.time()))
                        setattr(args, "_partial_since", 0)
                    setattr(args, "_partial_since", int(getattr(args, "_partial_since")) + 1)
                    now = float(time.time())
                    last_t = float(getattr(args, "_partial_last_t"))
                    since = int(getattr(args, "_partial_since"))
                    trig_t = float(getattr(args, "partial_every_sec", 0.0) or 0.0)
                    trig_n = int(getattr(args, "partial_every_seqs", 0) or 0)
                    if (trig_n > 0 and since >= trig_n) or (trig_t > 0 and (now - last_t) >= trig_t):
                        try:
                            done_count = int(np.asarray(cache.done, dtype=bool).sum())
                            if done_count > 0:
                                _write_cse_results(
                                    out_dir=str(args.out_dir),
                                    tasks=tasks,
                                    multitask_mode=multitask_mode,
                                    temperature=T,
                                    args=args,
                                    per_seq=cache.per_seq,
                                    present_from=cache.present_from,
                                    strata=strata,
                                    n_strata=n_strata,
                                    complete=False,
                                    done_count=done_count,
                                    write_npz=bool(getattr(args, "partial_npz", False)),
                                    allow_bootstrap=bool(getattr(args, "partial_bootstrap", False)),
                                )
                        except Exception:
                            pass
                        setattr(args, "_partial_last_t", now)
                        setattr(args, "_partial_since", 0)

        if cache is not None:
            try:
                cache.per_seq.flush()
                cache.present_from.flush()
                cache.done.flush()
            except Exception:
                pass
            done_all = bool(np.all(np.asarray(cache.done, dtype=bool)))
            if not done_all:
                if num_shards > 1:
                    print(f"[info] shard {shard_id}/{num_shards} finished; cache incomplete, run other shards then rerun with --resume.")
                    return 0
                raise SystemExit("Cache incomplete; rerun with --resume to continue.")

    uncontrolled = np.full((K, 20, 20), np.nan, dtype=float)
    controlled = np.full((K, 20, 20), np.nan, dtype=float)
    control_stats: Dict[str, Any] = {}

    for f in range(20):
        eligible = present_from[:, f]
        if not np.any(eligible):
            continue
        vals = per_seq[eligible, :, f, :]  # (n,K,20)
        uncontrolled[:, f, :] = np.nanmean(vals, axis=0)
        if str(args.control).lower() == "stratify":
            ctl_row, stats = _stratified_mean(
                values=vals,
                eligible=np.ones((vals.shape[0],), dtype=bool),
                strata=strata[eligible],
                n_strata=n_strata,
                min_stratum_n=int(args.min_stratum_n),
            )
            controlled[:, f, :] = ctl_row
            control_stats[AA20[f]] = stats
        else:
            controlled[:, f, :] = uncontrolled[:, f, :]

    interven_unc = _intervenability(uncontrolled)
    interven_ctl = _intervenability(controlled)

    ci: Optional[Dict[str, np.ndarray]] = None
    if int(args.bootstrap) > 0:
        ci = _bootstrap_ci(
            per_seq=per_seq.astype(float),
            present_from=present_from,
            strata=strata,
            n_strata=n_strata,
            n_boot=int(args.bootstrap),
            seed=int(args.seed),
            min_stratum_n=int(args.min_stratum_n),
        )

    attn_scores = _load_attn_dump_aa_scores(args.attn_dump_jsonl) if args.attn_dump_jsonl else None
    attn_vs_interven: Dict[str, Any] = {}
    if attn_scores is not None:
        for k, tname in enumerate(tasks):
            rho_unc = _spearmanr(attn_scores, interven_unc[k])
            rho_ctl = _spearmanr(attn_scores, interven_ctl[k])
            attn_vs_interven[tname] = {
                "spearman_unc": float(rho_unc),
                "spearman_ctl": float(rho_ctl),
                "attn_scores": attn_scores.tolist(),
            }

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "cse_results.json")
    out_npz = os.path.join(args.out_dir, "cse_results.npz")

    payload: Dict[str, Any] = {
        "aa20": AA20,
        "tasks": tasks,
        "n_sequences": int(N),
        "multitask_mode": multitask_mode,
        "aggregation": str(args.aggregation),
        "random_repeats": int(args.random_repeats) if str(args.aggregation).lower() == "random" else 0,
        "temperature": float(T),
        "control": str(args.control),
        "strata": {
            "l_bin": int(args.l_bin),
            "q_bin": float(args.q_bin),
            "h_bin": float(args.h_bin),
            "h_weight": float(args.h_weight),
            "n_strata": int(n_strata),
            "min_stratum_n": int(args.min_stratum_n),
            "per_from_stats": control_stats,
        },
        "uncontrolled": uncontrolled.tolist(),
        "controlled": controlled.tolist(),
        "intervenability_uncontrolled": interven_unc.tolist(),
        "intervenability_controlled": interven_ctl.tolist(),
        "n_with_from": {AA20[i]: int(present_from[:, i].sum()) for i in range(20)},
        "attn_vs_intervenability": attn_vs_interven,
    }

    if ci is not None:
        payload["ci95"] = {k: v.tolist() for k, v in ci.items()}

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    np.savez_compressed(
        out_npz,
        aa20=np.array(list(AA20)),
        tasks=np.array(tasks),
        per_seq=per_seq,
        present_from=present_from,
        strata=strata,
        uncontrolled=uncontrolled,
        controlled=controlled,
        intervenability_uncontrolled=interven_unc,
        intervenability_controlled=interven_ctl,
        **({k: v for k, v in (ci or {}).items()}),
    )

    if bool(args.no_plots):
        if bool(getattr(args, "cleanup_cache", False)) and bool(getattr(args, "cache", False) or getattr(args, "resume", False) or getattr(args, "finalize_only", False)):
            if int(getattr(args, "shard_id", 0) or 0) == 0:
                _cleanup_cache_files(_cache_dir_from_args(args), int(getattr(args, "num_shards", 1) or 1))
        return 0

    vmax = float(args.plot_vmax) if float(args.plot_vmax) > 0 else None
    for k, tname in enumerate(tasks):
        # Controlled substitution effect heatmap.
        _plot_heatmap(
            os.path.join(args.out_dir, f"controlled_substitution_effect_heatmap_{tname}.png"),
            controlled[k],
            title=f"{tname}: controlled substitution effect (CSE; Δlogit)",
            vmax=vmax,
        )
        # Residue intervenability bar plot.
        _plot_bar(
            os.path.join(args.out_dir, f"residue_intervenability_barplot_{tname}.png"),
            list(AA20),
            interven_ctl[k],
            title=f"{tname}: per-residue intervenability (mean CSE)",
        )

    if bool(getattr(args, "cleanup_cache", False)) and bool(getattr(args, "cache", False) or getattr(args, "resume", False) or getattr(args, "finalize_only", False)):
        if int(getattr(args, "shard_id", 0) or 0) == 0:
            _cleanup_cache_files(_cache_dir_from_args(args), int(getattr(args, "num_shards", 1) or 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
