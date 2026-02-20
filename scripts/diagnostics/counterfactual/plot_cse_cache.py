#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Plot CSE/intervenability figures from cached `cse_results.npz` (no model inference).

Typical usage:
  python plot_cse_cache.py --out_dir runs/test/hemo_ism_cse --what intervenability --mode signed
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt  # type: ignore
    from matplotlib.colors import FuncNorm, LinearSegmentedColormap  # type: ignore
    from matplotlib.ticker import FormatStrFormatter  # type: ignore

    HAVE_MPL = True
    plt.switch_backend("Agg")
except Exception:
    HAVE_MPL = False
    plt = None
    LinearSegmentedColormap = None  # type: ignore
    FuncNorm = None  # type: ignore
    FormatStrFormatter = None  # type: ignore


_FONT_TICK = 14
_FONT_LABEL = 16
_FONT_TITLE = 18

_COLOR_RED = "#C93735"
_COLOR_BLUE = "#333A8C"
_COLOR_GRAY = "#999999"
_ALPHA_MIN = 0.6
_ALPHA_GAMMA_DEFAULT = 0.35
_CONTRAST_GAMMA_DEFAULT = 0.25


def _cse_diverging_cmap():
    if LinearSegmentedColormap is None:
        raise RuntimeError("matplotlib not available")
    cmap = LinearSegmentedColormap.from_list("cse_rb", [_COLOR_BLUE, "#FFFFFF", _COLOR_RED], N=256)
    cmap.set_bad(color="#FFFFFF", alpha=0.0)
    return cmap


def _format_colorbar(cbar, vmax: float, n_ticks: int = 7) -> None:
    try:
        v = float(vmax)
    except Exception:
        return
    if not (np.isfinite(v) and v > 0):
        return
    try:
        cbar.set_ticks(np.linspace(-v, v, int(n_ticks)))
    except Exception:
        pass
    if FormatStrFormatter is not None:
        if v < 1:
            fmt = "%.2f"
        elif v < 10:
            fmt = "%.1f"
        else:
            fmt = "%.0f"
        try:
            cbar.ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        except Exception:
            pass
    try:
        cbar.ax.minorticks_off()
    except Exception:
        pass
    try:
        cbar.update_ticks()
    except Exception:
        pass


def _cse_diverging_norm(vmax: float, gamma: float = _CONTRAST_GAMMA_DEFAULT):
    if FuncNorm is None:
        return None
    g = float(gamma)
    if not (np.isfinite(g) and g > 0):
        return None
    if abs(g - 1.0) < 1e-8:
        return None
    v = float(vmax)
    if not (np.isfinite(v) and v > 0):
        return None

    def forward(x):
        x = np.asarray(x, dtype=float)
        u = np.clip(x / v, -1.0, 1.0)
        return np.sign(u) * (np.abs(u) ** g) * v

    def inverse(y):
        y = np.asarray(y, dtype=float)
        u = np.clip(y / v, -1.0, 1.0)
        return np.sign(u) * (np.abs(u) ** (1.0 / g)) * v

    return FuncNorm((forward, inverse), vmin=-v, vmax=v)


def _alpha_from_values(
    values: np.ndarray,
    vmax: float,
    alpha_min: float = _ALPHA_MIN,
    alpha_gamma: float = _ALPHA_GAMMA_DEFAULT,
) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    out = np.zeros_like(a, dtype=float)
    if not (np.isfinite(float(vmax)) and float(vmax) > 0):
        out[np.isfinite(a)] = 1.0
        return out
    g = float(alpha_gamma)
    if not (np.isfinite(g) and g > 0):
        g = 1.0
    m = np.isfinite(a)
    t = np.clip(np.abs(a[m]) / float(vmax), 0.0, 1.0)
    out[m] = float(alpha_min) + (1.0 - float(alpha_min)) * (t**g)
    return out


def _load_npz(out_dir: str) -> dict:
    path = os.path.join(out_dir, "cse_results.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Not found: {path}")
    return dict(np.load(path, allow_pickle=True))


def _load_cse_results_json(out_dir: str) -> dict:
    path = os.path.join(out_dir, "cse_results.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    aa20 = str(payload.get("aa20") or "ACDEFGHIKLMNPQRSTVWY")
    tasks = payload.get("tasks") or ["task0"]

    def _as_mat(x) -> np.ndarray:
        a = np.asarray(x, dtype=float)
        if a.ndim == 2:
            a = a[None, :, :]
        return a

    out: dict = {
        "aa20": np.array(list(aa20)),
        "tasks": np.array([str(t) for t in tasks]),
        "uncontrolled": _as_mat(payload.get("uncontrolled", [])),
        "controlled": _as_mat(payload.get("controlled", [])),
    }
    return out


def _load_from_ism_cache(out_dir: str) -> dict:
    cache_done = os.path.join(out_dir, ".ism_cache_done.npy")
    cache_present = os.path.join(out_dir, ".ism_cache_present_from.npy")
    cache_per_seq = os.path.join(out_dir, ".ism_cache_per_seq.npy")
    meta_path = os.path.join(out_dir, ".ism_cache_meta.json")

    for p in [cache_done, cache_present, cache_per_seq, meta_path]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Not found: {p}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    tasks = meta.get("tasks") or ["task0"]
    aa20 = "ACDEFGHIKLMNPQRSTVWY"

    done = np.load(cache_done, mmap_mode="r")
    present_from = np.load(cache_present, mmap_mode="r")
    per_seq = np.load(cache_per_seq, mmap_mode="r")  # (N,K,20,20) float32

    done_b = np.asarray(done, dtype=bool)
    N = int(done_b.shape[0])
    if present_from.shape[0] != N or per_seq.shape[0] != N:
        raise ValueError("cache shape mismatch")

    K = int(per_seq.shape[1])
    uncontrolled = np.full((K, 20, 20), np.nan, dtype=float)
    controlled = np.full((K, 20, 20), np.nan, dtype=float)

    for f in range(20):
        eligible = done_b & np.asarray(present_from[:, f], dtype=bool)
        if not np.any(eligible):
            continue
        vals = per_seq[eligible, :, f, :]  # (n,K,20)
        uncontrolled[:, f, :] = np.nanmean(vals.astype(float), axis=0)
        controlled[:, f, :] = uncontrolled[:, f, :]

    out: dict = {
        "aa20": np.array(list(aa20)),
        "tasks": np.array([str(t) for t in tasks]),
        "uncontrolled": uncontrolled,
        "controlled": controlled,
        "per_seq": per_seq,
        "present_from": present_from,
        "done": done,
        "done_count": np.array([int(done_b.sum())], dtype=np.int64),
        "complete": np.array([1 if bool(np.all(done_b)) else 0], dtype=np.int8),
    }
    return out


def _load_cse_data(out_dir: str) -> dict:
    try:
        return _load_npz(out_dir)
    except FileNotFoundError:
        pass
    try:
        return _load_cse_results_json(out_dir)
    except FileNotFoundError:
        pass
    return _load_from_ism_cache(out_dir)


def _coerce_str_list(x: object) -> list[str]:
    arr = np.asarray(x)
    if arr.ndim == 0:
        return [str(arr.item())]
    return [str(v) for v in arr.tolist()]


def _coerce_aa20(x: object) -> str:
    if isinstance(x, str):
        s = x.strip()
        if len(s) == 20:
            return s
    arr = np.asarray(x)
    if arr.ndim == 0:
        s = str(arr.item()).strip()
        return s if len(s) == 20 else "ACDEFGHIKLMNPQRSTVWY"
    vals = [str(v) for v in arr.tolist()]
    s = "".join(vals)
    return s if len(s) == 20 else "ACDEFGHIKLMNPQRSTVWY"


def _intervenability_scores(mat: np.ndarray, mode: str) -> np.ndarray:
    """
    mat: (K,20,20)
    Returns: (K,20)
      - mode=abs: mean(|CSE|) over to-AA (exclude diagonal)
      - mode=signed: mean(CSE) over to-AA (exclude diagonal)
    """
    a = np.asarray(mat, dtype=float).copy()
    K = int(a.shape[0])
    out = np.full((K, 20), np.nan, dtype=float)
    for k in range(K):
        m = a[k]
        np.fill_diagonal(m, np.nan)
        if mode == "signed":
            x = m
        else:
            x = np.abs(m)
        # Avoid noisy "Mean of empty slice" warnings when a row is all-NaN.
        counts = np.sum(np.isfinite(x), axis=1)
        sums = np.nansum(x, axis=1)
        out[k] = np.divide(sums, counts, out=np.full((20,), np.nan, dtype=float), where=counts > 0)
    return out


def _plot_intervenability(
    out_path: str,
    aa20: Sequence[str],
    y: np.ndarray,
    title: str,
    mode: str,
    sort: str,
    dpi: int,
    color_vmax: Optional[float] = None,
    contrast_gamma: float = _CONTRAST_GAMMA_DEFAULT,
    alpha_gamma: float = _ALPHA_GAMMA_DEFAULT,
) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")

    yy = np.asarray(y, dtype=float)
    if sort == "abs":
        order = np.argsort(-np.nan_to_num(np.abs(yy), nan=-1e9))
    elif sort == "desc":
        order = np.argsort(-np.nan_to_num(yy, nan=-1e9))
    else:
        order = np.arange(len(aa20))

    fig = plt.figure(figsize=(9.2, 4.2))
    if mode == "signed":
        vmax = float(color_vmax) if color_vmax is not None and np.isfinite(float(color_vmax)) else float(
            np.nanmax(np.abs(yy)) if yy.size else 1.0
        )
        vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
        cmap = _cse_diverging_cmap()
        y_clip = np.clip(yy[order], -vmax, vmax)
        norm = _cse_diverging_norm(vmax, gamma=float(contrast_gamma))
        t = norm(y_clip) if norm is not None else (y_clip + vmax) / (2.0 * vmax)
        colors = cmap(t)
        colors[:, 3] = _alpha_from_values(y_clip, vmax=vmax, alpha_gamma=float(alpha_gamma))
        plt.axhline(0.0, color=_COLOR_GRAY, lw=1)
    else:
        colors = _COLOR_BLUE
    plt.bar(np.arange(len(order)), yy[order], color=colors)
    plt.xticks(np.arange(len(order)), [aa20[i] for i in order], fontsize=_FONT_TICK)
    plt.yticks(fontsize=_FONT_TICK)
    plt.ylabel(
        "Intervenability (mean CSE)" if mode == "signed" else "Intervenability  E[|CSE(from→to)|]",
        fontsize=_FONT_LABEL,
    )
    if str(title or "").strip():
        plt.title(title, fontsize=_FONT_TITLE)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _auto_heatmap_vmax(mat_20x20: np.ndarray) -> float:
    a = np.asarray(mat_20x20, dtype=float).copy()
    if a.shape != (20, 20):
        raise ValueError("expects shape (20,20)")
    np.fill_diagonal(a, np.nan)
    vals = np.abs(a[np.isfinite(a)])
    if vals.size == 0:
        return 1.0
    v = np.percentile(vals, 99.0)
    return float(v) if np.isfinite(v) and v > 0 else 1.0


def _plot_heatmap(
    out_path: str,
    mat: np.ndarray,
    title: str,
    aa20: Sequence[str],
    vmax: Optional[float],
    dpi: int,
    contrast_gamma: float = _CONTRAST_GAMMA_DEFAULT,
    alpha_gamma: float = _ALPHA_GAMMA_DEFAULT,
) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")
    a = np.asarray(mat, dtype=float).copy()
    if a.shape != (20, 20):
        raise ValueError("heatmap expects shape (20,20)")
    np.fill_diagonal(a, np.nan)
    if vmax is None or not np.isfinite(float(vmax)):
        vmax = _auto_heatmap_vmax(a)
    fig = plt.figure(figsize=(8.2, 7.0))
    norm = _cse_diverging_norm(float(vmax), gamma=float(contrast_gamma))
    imshow_kwargs = dict(
        cmap=_cse_diverging_cmap(),
        aspect="auto",
        alpha=_alpha_from_values(a, vmax=float(vmax), alpha_gamma=float(alpha_gamma)),
    )
    if norm is not None:
        imshow_kwargs["norm"] = norm
    else:
        imshow_kwargs["vmin"] = -float(vmax)
        imshow_kwargs["vmax"] = float(vmax)
    plt.imshow(a, **imshow_kwargs)
    plt.xticks(range(20), list(aa20), fontsize=_FONT_TICK)
    plt.yticks(range(20), list(aa20), fontsize=_FONT_TICK)
    plt.xlabel("to-AA", fontsize=_FONT_LABEL)
    plt.ylabel("from-AA", fontsize=_FONT_LABEL)
    if str(title or "").strip():
        plt.title(title, fontsize=_FONT_TITLE)
    cbar = plt.colorbar(label="CSE (delta-logit)")
    cbar.ax.tick_params(labelsize=_FONT_TICK)
    cbar.set_label("CSE (delta-logit)", fontsize=_FONT_LABEL)
    _format_colorbar(cbar, vmax=float(vmax))
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _plot_heatmap_stack(
    out_path: str,
    aa20: Sequence[str],
    mats: Sequence[np.ndarray],
    row_labels: Optional[Sequence[str]],
    dpi: int,
    vmax: Optional[float] = None,
    contrast_gamma: float = _CONTRAST_GAMMA_DEFAULT,
    alpha_gamma: float = _ALPHA_GAMMA_DEFAULT,
) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")
    mats2 = []
    for m in mats:
        a = np.asarray(m, dtype=float).copy()
        if a.shape != (20, 20):
            raise ValueError("heatmap expects shape (20,20)")
        np.fill_diagonal(a, np.nan)
        mats2.append(a)
    if not mats2:
        raise ValueError("no mats")

    if vmax is None or not np.isfinite(float(vmax)):
        vmax = max(_auto_heatmap_vmax(m) for m in mats2)
    vmax = float(vmax) if np.isfinite(float(vmax)) and float(vmax) > 0 else 1.0

    n_rows = len(mats2)
    fig = plt.figure(figsize=(8.8, 7.2 * n_rows), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, 2, width_ratios=[1.0, 0.05], wspace=0.06, hspace=0.18)
    cax = fig.add_subplot(gs[:, 1])

    cmap = _cse_diverging_cmap()
    norm = _cse_diverging_norm(vmax, gamma=float(contrast_gamma))
    im = None
    for r in range(n_rows):
        ax = fig.add_subplot(gs[r, 0])
        imshow_kwargs = dict(
            cmap=cmap,
            aspect="equal",
            alpha=_alpha_from_values(mats2[r], vmax=vmax, alpha_gamma=float(alpha_gamma)),
        )
        if norm is not None:
            imshow_kwargs["norm"] = norm
        else:
            imshow_kwargs["vmin"] = -vmax
            imshow_kwargs["vmax"] = vmax
        im = ax.imshow(mats2[r], **imshow_kwargs)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(range(20))
        ax.set_xticklabels(list(aa20), fontsize=_FONT_TICK)
        ax.set_yticks(range(20))
        ax.set_yticklabels(list(aa20), fontsize=_FONT_TICK)
        ax.tick_params(axis="both", labelsize=_FONT_TICK)
        if r == n_rows - 1:
            ax.set_xlabel("to-AA", fontsize=_FONT_LABEL)
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])
        ax.set_ylabel("from-AA", fontsize=_FONT_LABEL)
        if row_labels:
            ax.set_title(str(row_labels[r]), loc="left", fontsize=_FONT_TICK)

    if im is None:
        raise RuntimeError("no heatmap rendered")
    cbar = fig.colorbar(im, cax=cax, label="CSE (delta-logit)")
    cbar.ax.tick_params(labelsize=max(11, _FONT_TICK - 2))
    cbar.set_label("CSE (delta-logit)", fontsize=_FONT_LABEL)
    _format_colorbar(cbar, vmax=float(vmax))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _plot_heatmap_intervenability_panel(
    out_path: str,
    aa20: Sequence[str],
    cse_20x20: np.ndarray,
    intervenability_y: np.ndarray,
    mode: str,
    dpi: int,
    vmax: Optional[float] = None,
    contrast_gamma: float = _CONTRAST_GAMMA_DEFAULT,
    alpha_gamma: float = _ALPHA_GAMMA_DEFAULT,
    sort: str = "abs",
) -> None:
    _plot_heatmap_intervenability_panel_stack(
        out_path=out_path,
        aa20=aa20,
        cse_20x20_list=[cse_20x20],
        intervenability_y_list=[intervenability_y],
        mode=mode,
        dpi=dpi,
        vmax=vmax,
        row_labels=None,
        contrast_gamma=float(contrast_gamma),
        alpha_gamma=float(alpha_gamma),
        sort=str(sort),
        fixed_layout=True,
    )


def _plot_heatmap_intervenability_panel_stack(
    out_path: str,
    aa20: Sequence[str],
    cse_20x20_list: Sequence[np.ndarray],
    intervenability_y_list: Sequence[np.ndarray],
    mode: str,
    dpi: int,
    vmax: Optional[float] = None,
    row_labels: Optional[Sequence[str]] = None,
    contrast_gamma: float = _CONTRAST_GAMMA_DEFAULT,
    alpha_gamma: float = _ALPHA_GAMMA_DEFAULT,
    sort: str = "abs",
    fixed_layout: bool = False,
) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")

    if len(cse_20x20_list) != len(intervenability_y_list):
        raise ValueError("cse_20x20_list and intervenability_y_list must have same length")
    n_rows = int(len(cse_20x20_list))
    if n_rows < 1:
        raise ValueError("empty panel stack")

    mats = []
    for m in cse_20x20_list:
        a = np.asarray(m, dtype=float).copy()
        if a.shape != (20, 20):
            raise ValueError("cse_20x20 expects shape (20,20)")
        np.fill_diagonal(a, np.nan)
        mats.append(a)

    ys = []
    for y in intervenability_y_list:
        yy = np.asarray(y, dtype=float).reshape(-1)
        if yy.size != 20:
            raise ValueError("intervenability_y expects length 20")
        ys.append(yy)

    if vmax is None or not np.isfinite(float(vmax)):
        vmax = max(_auto_heatmap_vmax(m) for m in mats)
    vmax = float(vmax) if np.isfinite(float(vmax)) and float(vmax) > 0 else 1.0

    yy0 = ys[0]
    sort = str(sort or "abs").strip().lower()
    if sort == "none":
        order = np.arange(20)
    elif sort == "desc":
        order = np.argsort(-np.nan_to_num(yy0, nan=-1e9))
    else:  # abs
        order = np.argsort(-np.nan_to_num(np.abs(yy0), nan=-1e9))
    aa_sorted = [str(aa20[i]) for i in order.tolist()]

    row_h = 6.8
    fig_w = 18.0
    fig_h = max(row_h, row_h * n_rows)
    fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=False)
    gs = fig.add_gridspec(n_rows, 3, width_ratios=[1.0, 1.55, 0.05], wspace=0.18, hspace=0.28)
    cax = fig.add_subplot(gs[:, 2])

    cmap = _cse_diverging_cmap()
    norm = _cse_diverging_norm(vmax, gamma=float(contrast_gamma))
    im = None
    ax_pairs = []
    for r in range(n_rows):
        ax_hm = fig.add_subplot(gs[r, 0])
        ax_iv = fig.add_subplot(gs[r, 1])
        ax_pairs.append((ax_hm, ax_iv))

        imshow_kwargs = dict(
            cmap=cmap,
            aspect="equal",
            alpha=_alpha_from_values(mats[r], vmax=vmax, alpha_gamma=float(alpha_gamma)),
        )
        if norm is not None:
            imshow_kwargs["norm"] = norm
        else:
            imshow_kwargs["vmin"] = -vmax
            imshow_kwargs["vmax"] = vmax
        im = ax_hm.imshow(mats[r], **imshow_kwargs)
        ax_hm.set_aspect("equal", adjustable="box")
        ax_hm.set_xticks(range(20))
        ax_hm.set_xticklabels(list(aa20), fontsize=_FONT_TICK)
        ax_hm.set_yticks(range(20))
        ax_hm.set_yticklabels(list(aa20), fontsize=_FONT_TICK)
        ax_hm.tick_params(axis="both", labelsize=_FONT_TICK)
        if r == n_rows - 1:
            ax_hm.set_xlabel("to-AA", fontsize=_FONT_LABEL)
        else:
            ax_hm.set_xlabel("")
            ax_hm.set_xticklabels([])
        ax_hm.set_ylabel("from-AA", fontsize=_FONT_LABEL)
        if row_labels:
            ax_hm.set_title(str(row_labels[r]), loc="left", fontsize=_FONT_TICK)

        yy = ys[r][order]
        if mode == "signed":
            yy_clip = np.clip(yy, -vmax, vmax)
            t = norm(yy_clip) if norm is not None else (yy_clip + vmax) / (2.0 * vmax)
            colors = cmap(t)
            colors[:, 3] = _alpha_from_values(yy_clip, vmax=vmax, alpha_gamma=float(alpha_gamma))
            ax_iv.axhline(0.0, color=_COLOR_GRAY, lw=1)
            ylabel = "Intervenability (mean CSE)"
        else:
            colors = _COLOR_BLUE
            ylabel = "Intervenability  E[|CSE(from→to)|]"

        ax_iv.bar(np.arange(20), yy, color=colors)
        ax_iv.set_xticks(np.arange(20))
        ax_iv.set_xticklabels(aa_sorted, fontsize=_FONT_TICK)
        ax_iv.tick_params(axis="y", labelsize=_FONT_TICK)
        ax_iv.set_ylabel(ylabel, fontsize=_FONT_LABEL)
        if r != n_rows - 1:
            ax_iv.set_xlabel("")
            ax_iv.set_xticklabels([])
        else:
            ax_iv.set_xlabel("AA", fontsize=_FONT_LABEL)

    if im is None:
        raise RuntimeError("no image rendered")
    cbar = fig.colorbar(im, cax=cax, label="CSE (delta-logit)")
    cbar.ax.tick_params(labelsize=max(11, _FONT_TICK - 2))
    cbar.set_label("CSE (delta-logit)", fontsize=_FONT_LABEL)
    _format_colorbar(cbar, vmax=float(vmax))

    fig.subplots_adjust(left=0.055, right=0.99, top=0.965, bottom=0.11)

    # Post-adjust layout fixes:
    # - Equalize left/right axes heights (heatmap is square and may shrink).
    # - Ensure the right y-label doesn't overlap the heatmap (auto-expand width if needed).
    # - Pull the colorbar close to the plots.
    for _iter in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        changed = False

        for ax_hm, ax_iv in ax_pairs:
            pos_hm = ax_hm.get_position()
            pos_iv = ax_iv.get_position()

            ax_iv.set_position([pos_iv.x0, pos_hm.y0, pos_iv.width, pos_hm.height])

            # If the y-label spills into the heatmap area, shift the right axis to the right.
            label_bbox_fig = ax_iv.yaxis.label.get_window_extent(renderer=renderer).transformed(fig.transFigure.inverted())
            needed_left = pos_hm.x1 + 0.030
            if label_bbox_fig.x0 < needed_left:
                delta = needed_left - label_bbox_fig.x0
                pos_iv2 = ax_iv.get_position()
                new_x0 = pos_iv2.x0 + delta
                new_w = pos_iv2.x1 - new_x0
                if new_w < 0.30:
                    if not fixed_layout:
                        # Expand figure width and retry.
                        w_in, h_in = fig.get_size_inches()
                        fig.set_size_inches(w_in * 1.12, h_in, forward=True)
                        changed = True
                else:
                    ax_iv.set_position([new_x0, pos_iv2.y0, new_w, pos_iv2.height])
                    changed = True

        # Reposition colorbar to sit close to the right subplot group.
        x1_max = max(ax_iv.get_position().x1 for _ax_hm, ax_iv in ax_pairs)
        y0_min = min(ax_hm.get_position().y0 for ax_hm, _ax_iv in ax_pairs)
        y1_max = max(ax_hm.get_position().y1 for ax_hm, _ax_iv in ax_pairs)
        pad = 0.010
        width = 0.014
        x0 = x1_max + pad
        right_lim = 0.99
        if x0 + width > right_lim:
            width = max(0.010, right_lim - x0)
        pad_y = 0.008
        cax.set_position([x0, y0_min + pad_y, width, max(0.05, (y1_max - y0_min) - 2 * pad_y)])

        if not changed:
            break

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _plot_scatter_compare(out_path: str, x: np.ndarray, y: np.ndarray, title: str, dpi: int) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    m = np.isfinite(x) & np.isfinite(y)
    fig = plt.figure(figsize=(5.4, 5.0))
    plt.scatter(x[m], y[m], s=6, alpha=0.35, color="#333333")
    lim = np.nanpercentile(np.abs(np.concatenate([x[m], y[m]])), 99.0) if int(m.sum()) else float("nan")
    if np.isfinite(lim) and lim > 0:
        plt.xlim(-lim, lim)
        plt.ylim(-lim, lim)
    plt.axhline(0, lw=1, color=_COLOR_GRAY)
    plt.axvline(0, lw=1, color=_COLOR_GRAY)
    plt.xticks(fontsize=_FONT_TICK)
    plt.yticks(fontsize=_FONT_TICK)
    plt.xlabel("uncontrolled CSE", fontsize=_FONT_LABEL)
    plt.ylabel("controlled CSE", fontsize=_FONT_LABEL)
    plt.title(title, fontsize=_FONT_TITLE)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _plot_scatter_compare_stack(
    out_path: str,
    xs: Sequence[np.ndarray],
    ys: Sequence[np.ndarray],
    row_labels: Optional[Sequence[str]],
    dpi: int,
) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")
    if len(xs) != len(ys):
        raise ValueError("xs/ys length mismatch")
    n_rows = len(xs)
    if n_rows < 1:
        raise ValueError("no rows")

    x_flat = []
    y_flat = []
    for x, y in zip(xs, ys):
        xf = np.asarray(x, dtype=float).reshape(-1)
        yf = np.asarray(y, dtype=float).reshape(-1)
        m = np.isfinite(xf) & np.isfinite(yf)
        x_flat.append(xf[m])
        y_flat.append(yf[m])

    all_x = np.concatenate(x_flat) if x_flat else np.array([])
    all_y = np.concatenate(y_flat) if y_flat else np.array([])
    all_abs = np.abs(np.concatenate([all_x, all_y])) if all_x.size or all_y.size else np.array([])
    lim = np.nanpercentile(all_abs, 99.0) if all_abs.size else float("nan")
    lim = float(lim) if np.isfinite(lim) and lim > 0 else None

    fig_h = 5.2 * n_rows
    fig = plt.figure(figsize=(6.2, fig_h), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, 1, hspace=0.22)

    for r in range(n_rows):
        ax = fig.add_subplot(gs[r, 0])
        ax.scatter(x_flat[r], y_flat[r], s=6, alpha=0.35, color="#333333")
        if lim is not None:
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
        ax.axhline(0, lw=1, color=_COLOR_GRAY)
        ax.axvline(0, lw=1, color=_COLOR_GRAY)
        ax.tick_params(axis="both", labelsize=_FONT_TICK)
        if r == n_rows - 1:
            ax.set_xlabel("uncontrolled CSE", fontsize=_FONT_LABEL)
        else:
            ax.set_xlabel("")
        ax.set_ylabel("controlled CSE", fontsize=_FONT_LABEL)
        if row_labels:
            ax.set_title(str(row_labels[r]), fontsize=_FONT_TITLE)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _plot_intervenability_stack(
    out_path: str,
    aa20: Sequence[str],
    ys: Sequence[np.ndarray],
    row_labels: Optional[Sequence[str]],
    mode: str,
    sort: str,
    dpi: int,
    color_vmax: Optional[float] = None,
    contrast_gamma: float = _CONTRAST_GAMMA_DEFAULT,
    alpha_gamma: float = _ALPHA_GAMMA_DEFAULT,
) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")
    if not ys:
        raise ValueError("empty ys")

    y0 = np.asarray(ys[0], dtype=float).reshape(-1)
    if y0.size != 20:
        raise ValueError("each y expects length 20")
    if sort == "abs":
        order = np.argsort(-np.nan_to_num(np.abs(y0), nan=-1e9))
    elif sort == "desc":
        order = np.argsort(-np.nan_to_num(y0, nan=-1e9))
    else:
        order = np.arange(len(aa20))

    n_rows = len(ys)
    fig = plt.figure(figsize=(9.4, 4.3 * n_rows), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, 1, hspace=0.22)

    if mode == "signed":
        vmax = float(color_vmax) if color_vmax is not None and np.isfinite(float(color_vmax)) else float(
            max(np.nanmax(np.abs(np.asarray(y, dtype=float))) for y in ys)
        )
        vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
        cmap = _cse_diverging_cmap()
        norm = _cse_diverging_norm(vmax, gamma=float(contrast_gamma))
    else:
        vmax = None
        cmap = None
        norm = None

    for r, y in enumerate(ys):
        ax = fig.add_subplot(gs[r, 0])
        yy = np.asarray(y, dtype=float).reshape(-1)
        if yy.size != 20:
            raise ValueError("each y expects length 20")
        if mode == "signed":
            y_clip = np.clip(yy[order], -float(vmax), float(vmax))
            t = norm(y_clip) if norm is not None else (y_clip + float(vmax)) / (2.0 * float(vmax))
            colors = cmap(t) if cmap is not None else _COLOR_BLUE
            try:
                colors[:, 3] = _alpha_from_values(y_clip, vmax=float(vmax), alpha_gamma=float(alpha_gamma))
            except Exception:
                pass
            ax.axhline(0.0, color=_COLOR_GRAY, lw=1)
        else:
            colors = _COLOR_BLUE
        ax.bar(np.arange(len(order)), yy[order], color=colors)
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels([aa20[i] for i in order], fontsize=_FONT_TICK)
        ax.tick_params(axis="y", labelsize=_FONT_TICK)
        ax.set_ylabel(
            "Intervenability (mean CSE)" if mode == "signed" else "Intervenability  E[|CSE(from→to)|]",
            fontsize=_FONT_LABEL,
        )
        if row_labels:
            ax.set_title(str(row_labels[r]), fontsize=_FONT_TITLE)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi))
    plt.close(fig)

def _topk_most_negative(mat_20x20: np.ndarray, aa20: Sequence[str], k: int) -> list[list[tuple[str, float]]]:
    m = np.asarray(mat_20x20, dtype=float)
    k = max(1, int(k))
    out: list[list[tuple[str, float]]] = []
    for fi in range(20):
        row = m[fi].copy()
        row[fi] = np.nan
        idx = np.where(np.isfinite(row))[0]
        if idx.size == 0:
            out.append([])
            continue
        order = idx[np.argsort(row[idx])]  # ascending: most negative first
        picks = order[:k].tolist()
        out.append([(aa20[tj], float(row[tj])) for tj in picks])
    return out


def _save_topk_csv(path: str, aa20: Sequence[str], topk: list[list[tuple[str, float]]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    k = max((len(r) for r in topk), default=0)
    header = ["from_aa"] + [f"to{i+1}" for i in range(k)] + [f"ace{i+1}" for i in range(k)]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for fi, from_aa in enumerate(aa20):
            row = topk[fi] if fi < len(topk) else []
            tos = [t for t, _v in row] + [""] * (k - len(row))
            vals = [f"{v:.6g}" for _t, v in row] + [""] * (k - len(row))
            w.writerow([from_aa] + tos + vals)


def _plot_topk_table(out_path: str, aa20: Sequence[str], topk: list[list[tuple[str, float]]], title: str, dpi: int) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")
    k = max((len(r) for r in topk), default=0)
    cols = ["from"] + [f"top{i+1}" for i in range(k)]
    cell_text: list[list[str]] = []
    for fi, from_aa in enumerate(aa20):
        row = [from_aa]
        for j in range(k):
            if fi < len(topk) and j < len(topk[fi]):
                to_aa, val = topk[fi][j]
                row.append(f"{to_aa} ({val:.2f})")
            else:
                row.append("")
        cell_text.append(row)

    fig_h = max(6.0, 0.38 * len(aa20) + 1.2)
    fig_w = max(7.0, 1.6 + 1.7 * (k + 1))
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = plt.gca()
    ax.axis("off")
    ax.set_title(title, fontsize=_FONT_TITLE, pad=12)
    tbl = ax.table(cellText=cell_text, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(_FONT_TICK)
    tbl.scale(1.0, 1.2)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _parse_pairs(s: str, aa_to_idx: dict[str, int]) -> list[tuple[str, str]]:
    text = str(s or "").strip()
    if not text:
        return []
    text = text.replace(";", ",").replace(" ", ",")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    out: list[tuple[str, str]] = []
    for p in parts:
        if "->" in p:
            a, b = p.split("->", 1)
        elif ":" in p:
            a, b = p.split(":", 1)
        else:
            continue
        a = a.strip().upper()
        b = b.strip().upper()
        if a in aa_to_idx and b in aa_to_idx and a != b:
            out.append((a, b))
    return out


def _select_pairs_auto(
    mat_20x20: np.ndarray,
    aa20: str,
    from_aas: Sequence[str],
    direction: str,
    k: int,
    aa_to_idx: dict[str, int],
) -> list[tuple[str, str]]:
    m = np.asarray(mat_20x20, dtype=float)
    direction = str(direction or "neg").strip().lower()
    k = max(1, int(k))
    pairs: list[tuple[str, str]] = []
    for a in from_aas:
        a_u = str(a).strip().upper()
        if a_u not in aa_to_idx:
            continue
        fi = aa_to_idx[a_u]
        row = m[fi].copy()
        row[fi] = np.nan
        idx = np.where(np.isfinite(row))[0]
        if idx.size == 0:
            continue
        if direction == "pos":
            order = idx[np.argsort(-row[idx])]
        else:
            order = idx[np.argsort(row[idx])]
        for tj in order[:k]:
            pairs.append((a_u, aa20[int(tj)]))
    return pairs


def _plot_pair_distributions(
    out_path: str,
    per_seq: np.ndarray,  # (N,K,20,20)
    tasks: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    kind: str,
    style: str,
    aa_to_idx: dict[str, int],
    dpi: int,
) -> None:
    if not HAVE_MPL or plt is None:
        raise RuntimeError("matplotlib not available")
    arr = np.asarray(per_seq)
    if arr.ndim != 4:
        raise ValueError("per_seq must have shape (N,K,20,20)")

    pairs = [(a, b) for (a, b) in pairs if a in aa_to_idx and b in aa_to_idx and a != b]
    if not pairs:
        raise ValueError("No valid pairs to plot.")

    K = int(arr.shape[1])
    n_pairs = len(pairs)
    fig_w = max(9.0, 0.85 * n_pairs + 1.8)
    fig_h = max(3.6, 1.0 + 2.4 * K)
    fig = plt.figure(figsize=(fig_w, fig_h))

    for k in range(K):
        ax = fig.add_subplot(K, 1, k + 1)
        data_list: list[np.ndarray] = []
        labels: list[str] = []
        for a, b in pairs:
            fi = aa_to_idx[a]
            tj = aa_to_idx[b]
            v = arr[:, k, fi, tj]
            v = v[np.isfinite(v)]
            data_list.append(v)
            labels.append(f"{a}→{b}\n(n={int(v.size)})")

        if str(style).lower() == "box":
            bp = ax.boxplot(data_list, vert=True, patch_artist=True, showfliers=False)
            for patch in bp["boxes"]:
                patch.set_facecolor(_COLOR_BLUE)
                patch.set_alpha(0.55)
        else:
            parts = ax.violinplot(data_list, showmeans=True, showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(_COLOR_BLUE)
                pc.set_edgecolor("black")
                pc.set_alpha(0.45)
            if "cmeans" in parts:
                parts["cmeans"].set_color("#111111")

        ax.axhline(0.0, color=_COLOR_GRAY, lw=1)
        ax.set_xticks(np.arange(1, n_pairs + 1))
        ax.set_xticklabels(labels, fontsize=_FONT_TICK)
        ax.tick_params(axis="y", labelsize=_FONT_TICK)
        ax.set_ylabel("Δ logit", fontsize=_FONT_LABEL)
        ax.set_title(f"{tasks[k]}: per-sequence Δ distribution ({kind})", fontsize=_FONT_TITLE)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out_dir",
        type=str,
        required=True,
        action="append",
        nargs="+",
        help="One or more directories containing cse_results.npz; order controls top→bottom stacking.",
    )
    p.add_argument(
        "--what",
        type=str,
        default="intervenability",
        choices=["intervenability", "topk", "dist", "heatmap", "compare", "panel", "all"],
    )
    p.add_argument("--which", type=str, default="both", choices=["controlled", "uncontrolled", "both"])
    p.add_argument("--mode", type=str, default="both", choices=["abs", "signed", "both"])
    p.add_argument("--sort", type=str, default="abs", choices=["abs", "desc", "none"])
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--tasks", type=str, default="", help="Comma-separated subset of task names (default: all)")
    p.add_argument(
        "--tasks_mode",
        type=str,
        default="strict",
        choices=["strict", "intersection", "union"],
        help="How to align tasks across multiple --out_dir; strict requires all, intersection keeps common, union keeps all (missing become NaN).",
    )
    p.add_argument("--plot_vmax", type=float, default=0.0, help="Heatmap vmax; 0 uses auto 99%%.")
    p.add_argument(
        "--alpha_gamma",
        type=float,
        default=_ALPHA_GAMMA_DEFAULT,
        help="Nonlinear alpha gamma (<1 boosts opacity for small magnitudes); final alpha in [alpha_min, 1].",
    )
    p.add_argument(
        "--contrast_gamma",
        type=float,
        default=_CONTRAST_GAMMA_DEFAULT,
        help="Nonlinear contrast gamma (<1 boosts small magnitudes); used for signed diverging colormap.",
    )
    p.add_argument(
        "--layout",
        type=str,
        default="auto",
        choices=["auto", "fixed"],
        help="Panel layout: auto may expand width to avoid overlaps; fixed keeps constant layout for reproducibility.",
    )
    p.add_argument("--k", type=int, default=5, help="Top-k to-AA per from-AA (for --what topk).")

    p.add_argument("--pairs", type=str, default="", help="Explicit pairs, e.g. 'L->F,L->K,L->A' (for --what dist).")
    p.add_argument("--dist_from", type=str, default="L,W,I", help="Comma-separated from-AAs for auto pair selection.")
    p.add_argument("--dist_k", type=int, default=3, help="Pairs per from-AA when auto-selecting.")
    p.add_argument("--dist_direction", type=str, default="neg", choices=["neg", "pos"], help="Auto-select direction.")
    p.add_argument("--dist_style", type=str, default="violin", choices=["violin", "box"], help="Distribution style.")
    return p


def main() -> int:
    args = build_argparser().parse_args()
    if not HAVE_MPL or plt is None:
        raise SystemExit("matplotlib not available; cannot render plots.")

    out_dirs = [d for group in (args.out_dir or []) for d in (group or [])]
    out_dirs = [str(d) for d in out_dirs if str(d).strip()]
    if not out_dirs:
        raise SystemExit("--out_dir required")

    abs_out_dirs = [os.path.abspath(d) for d in out_dirs]
    save_dir = abs_out_dirs[0] if len(abs_out_dirs) == 1 else os.path.commonpath(abs_out_dirs)
    if not os.path.isdir(save_dir):
        save_dir = os.path.dirname(save_dir) or "."

    datasets: list[tuple[str, dict]] = [(d, _load_cse_data(d)) for d in out_dirs]
    data0 = datasets[0][1]
    aa20 = _coerce_aa20(data0.get("aa20", "ACDEFGHIKLMNPQRSTVWY"))
    aa_to_idx = {a: i for i, a in enumerate(aa20)}

    tasks_per_dir = [_coerce_str_list(data.get("tasks", ["task0"])) for _d, data in datasets]
    row_labels = [os.path.basename(os.path.normpath(d)) or str(d) for d, _data in datasets]

    want_tasks = [s.strip() for s in str(args.tasks).split(",") if s.strip()]
    tasks_mode = str(args.tasks_mode or "strict").strip().lower()
    if want_tasks:
        task_names = want_tasks
    else:
        if tasks_mode == "union":
            seen: set[str] = set()
            task_names = []
            for ts in tasks_per_dir:
                for t in ts:
                    if t not in seen:
                        seen.add(t)
                        task_names.append(t)
        else:
            common = set(tasks_per_dir[0]) if tasks_per_dir else set()
            for ts in tasks_per_dir[1:]:
                common &= set(ts)
            task_names = [t for t in tasks_per_dir[0] if t in common] if tasks_per_dir else []
    if not task_names:
        raise SystemExit("No tasks selected after alignment.")

    # Align each dataset by task name (order follows `task_names`).
    keep_by_dir: list[list[Optional[int]]] = []
    for d, data in datasets:
        aa20_d = _coerce_aa20(data.get("aa20", aa20))
        if aa20_d != aa20:
            raise SystemExit(f"aa20 mismatch across out_dirs; first={aa20} vs {aa20_d} in {d}")
        tasks_d = _coerce_str_list(data.get("tasks", ["task0"]))
        t_to_i = {t: i for i, t in enumerate(tasks_d)}
        keep: list[Optional[int]] = []
        missing = []
        for t in task_names:
            if t not in t_to_i:
                keep.append(None)
                missing.append(t)
            else:
                keep.append(int(t_to_i[t]))
        if missing and tasks_mode == "strict":
            raise SystemExit(f"Task(s) {missing!r} not found in {d}")
        keep_by_dir.append(keep)

    vmax = float(args.plot_vmax) if float(args.plot_vmax) > 0 else None

    def _get_mat(data: dict, kind: str) -> np.ndarray:
        key = "controlled" if kind == "controlled" else "uncontrolled"
        m = np.asarray(data[key], dtype=float)
        if m.ndim == 2:
            m = m[None, :, :]
        return m

    kinds: list[str] = []
    if args.which in {"both", "uncontrolled"}:
        kinds.append("uncontrolled")
    if args.which in {"both", "controlled"}:
        kinds.append("controlled")

    def _iter_task_indices():
        for ti, tname in enumerate(task_names):
            yield ti, tname

    def _select_task(mat: np.ndarray, keep: list[Optional[int]], ti: int) -> np.ndarray:
        idx = keep[ti]
        if idx is None:
            return np.full((20, 20), np.nan, dtype=float)
        return mat[int(idx)]

    def _select_task_y(y: np.ndarray, keep: list[Optional[int]], ti: int) -> np.ndarray:
        idx = keep[ti]
        if idx is None:
            return np.full((20,), np.nan, dtype=float)
        return np.asarray(y[int(idx)], dtype=float)

    def _do_heatmap() -> None:
        if len(datasets) == 1:
            out_dir, data = datasets[0]
            keep = keep_by_dir[0]
            for kind in kinds:
                mat_all = _get_mat(data, kind)
                for ki, tname in enumerate(task_names):
                    out_path = os.path.join(out_dir, f"cse_heatmap_{tname}_{kind}.png")
                    mat = _select_task(mat_all, keep, ki)
                    _plot_heatmap(
                        out_path=out_path,
                        mat=mat,
                        title="",
                        aa20=aa20,
                        vmax=vmax,
                        dpi=int(args.dpi),
                        contrast_gamma=float(args.contrast_gamma),
                        alpha_gamma=float(args.alpha_gamma),
                    )
            return

        for kind in kinds:
            for ti, tname in _iter_task_indices():
                mats = []
                for (_out_dir, data), keep in zip(datasets, keep_by_dir):
                    mats.append(_select_task(_get_mat(data, kind), keep, ti))
                out_path = os.path.join(save_dir, f"cse_heatmap_{tname}_{kind}.png")
                _plot_heatmap_stack(
                    out_path=out_path,
                    aa20=aa20,
                    mats=mats,
                    row_labels=row_labels,
                    dpi=int(args.dpi),
                    vmax=vmax,
                    contrast_gamma=float(args.contrast_gamma),
                    alpha_gamma=float(args.alpha_gamma),
                )
        return

    def _do_compare() -> None:
        if len(datasets) == 1:
            out_dir, data = datasets[0]
            keep = keep_by_dir[0]
            unc_all = _get_mat(data, "uncontrolled")
            ctl_all = _get_mat(data, "controlled")
            for ki, tname in enumerate(task_names):
                out_path = os.path.join(out_dir, f"controlled_vs_uncontrolled_{tname}.png")
                _plot_scatter_compare(
                    out_path=out_path,
                    x=_select_task(unc_all, keep, ki),
                    y=_select_task(ctl_all, keep, ki),
                    title=f"{tname}: controlled vs uncontrolled CSE",
                    dpi=int(args.dpi),
                )
            return

        for ti, tname in _iter_task_indices():
            xs = []
            ys = []
            for (_out_dir, data), keep in zip(datasets, keep_by_dir):
                xs.append(_select_task(_get_mat(data, "uncontrolled"), keep, ti))
                ys.append(_select_task(_get_mat(data, "controlled"), keep, ti))
            out_path = os.path.join(save_dir, f"controlled_vs_uncontrolled_{tname}.png")
            _plot_scatter_compare_stack(out_path=out_path, xs=xs, ys=ys, row_labels=row_labels, dpi=int(args.dpi))

    def _do_intervenability() -> None:
        modes = ["abs", "signed"] if args.mode == "both" else [args.mode]
        if len(datasets) == 1:
            out_dir, data = datasets[0]
            keep = keep_by_dir[0]
            for kind in kinds:
                mat_all = _get_mat(data, kind)
                for mode in modes:
                    scores_all = _intervenability_scores(mat_all, mode=mode)
                    for ki, tname in enumerate(task_names):
                        suffix = "" if mode == "abs" else "_signed"
                        out_path = os.path.join(out_dir, f"intervenability_{tname}_{kind}{suffix}.png")
                        mat = _select_task(mat_all, keep, ki)
                        scores = _select_task_y(scores_all, keep, ki)
                        _plot_intervenability(
                            out_path=out_path,
                            aa20=aa20,
                            y=scores,
                            title="",
                            mode=mode,
                            sort=str(args.sort),
                            dpi=int(args.dpi),
                            color_vmax=((vmax if vmax is not None else _auto_heatmap_vmax(mat)) if mode == "signed" else None),
                            contrast_gamma=float(args.contrast_gamma),
                            alpha_gamma=float(args.alpha_gamma),
                        )
            return

        for kind in kinds:
            for mode in modes:
                for ti, tname in _iter_task_indices():
                    ys = []
                    mats = []
                    for (_out_dir, data), keep in zip(datasets, keep_by_dir):
                        mat_all = _get_mat(data, kind)
                        mats.append(_select_task(mat_all, keep, ti))
                        ys.append(_select_task_y(_intervenability_scores(mat_all, mode=mode), keep, ti))
                    suffix = "" if mode == "abs" else "_signed"
                    out_path = os.path.join(save_dir, f"intervenability_{tname}_{kind}{suffix}.png")
                    color_v = (
                        (vmax if vmax is not None else max(_auto_heatmap_vmax(m) for m in mats)) if mode == "signed" else None
                    )
                    _plot_intervenability_stack(
                        out_path=out_path,
                        aa20=aa20,
                        ys=ys,
                        row_labels=row_labels,
                        mode=mode,
                        sort=str(args.sort),
                        dpi=int(args.dpi),
                        color_vmax=color_v,
                        contrast_gamma=float(args.contrast_gamma),
                        alpha_gamma=float(args.alpha_gamma),
                    )
        return None

    def _do_panel() -> None:
        modes = ["abs", "signed"] if args.mode == "both" else [args.mode]
        if len(datasets) == 1:
            out_dir, data = datasets[0]
            keep = keep_by_dir[0]
            for kind in kinds:
                mat_all = _get_mat(data, kind)
                for mode in modes:
                    scores_all = _intervenability_scores(mat_all, mode=mode)
                    for ki, tname in enumerate(task_names):
                        suffix = "" if mode == "abs" else "_signed"
                        out_path = os.path.join(out_dir, f"cse_heatmap_intervenability_{tname}_{kind}{suffix}.png")
                        _plot_heatmap_intervenability_panel(
                            out_path=out_path,
                            aa20=aa20,
                            cse_20x20=_select_task(mat_all, keep, ki),
                            intervenability_y=_select_task_y(scores_all, keep, ki),
                            mode=mode,
                            dpi=int(args.dpi),
                            vmax=vmax,
                            contrast_gamma=float(args.contrast_gamma),
                            alpha_gamma=float(args.alpha_gamma),
                            sort=str(args.sort),
                        )
            return

        for kind in kinds:
            for mode in modes:
                for ti, tname in _iter_task_indices():
                    mats = []
                    ys = []
                    for (_out_dir, data), keep in zip(datasets, keep_by_dir):
                        mat_all = _get_mat(data, kind)
                        mats.append(_select_task(mat_all, keep, ti))
                        ys.append(_select_task_y(_intervenability_scores(mat_all, mode=mode), keep, ti))
                    suffix = "" if mode == "abs" else "_signed"
                    out_path = os.path.join(save_dir, f"cse_heatmap_intervenability_{tname}_{kind}{suffix}.png")
                    _plot_heatmap_intervenability_panel_stack(
                        out_path=out_path,
                        aa20=aa20,
                        cse_20x20_list=mats,
                        intervenability_y_list=ys,
                        mode=mode,
                        dpi=int(args.dpi),
                        vmax=vmax,
                        row_labels=row_labels,
                        contrast_gamma=float(args.contrast_gamma),
                        alpha_gamma=float(args.alpha_gamma),
                        sort=str(args.sort),
                        fixed_layout=(str(args.layout).lower() == "fixed"),
                    )
        return None

    def _do_topk() -> None:
        k = max(1, int(args.k))
        for (out_dir, data), keep in zip(datasets, keep_by_dir):
            for kind in kinds:
                mat_all = _get_mat(data, kind)
                for ki, tname in enumerate(task_names):
                    mat = _select_task(mat_all, keep, ki)
                    topk = _topk_most_negative(mat, aa20=aa20, k=k)
                    png = os.path.join(out_dir, f"topk_most_negative_{tname}_{kind}_k{k}.png")
                    csv_path = os.path.join(out_dir, f"topk_most_negative_{tname}_{kind}_k{k}.csv")
                    _save_topk_csv(csv_path, aa20=aa20, topk=topk)
                    _plot_topk_table(
                        png,
                        aa20=aa20,
                        topk=topk,
                        title=f"{tname}: top-{k} most negative to-AA per from-AA ({kind})",
                        dpi=int(args.dpi),
                    )
        return None

    def _do_dist() -> None:
        explicit_pairs = _parse_pairs(str(args.pairs), aa_to_idx=aa_to_idx)

        for (out_dir, data), keep in zip(datasets, keep_by_dir):
            # `per_seq` is only present in cse_results.npz or the ISM cache; cse_results.json omits it.
            per_seq = np.asarray(data.get("per_seq"))
            if per_seq.ndim != 4 or per_seq.shape[-2:] != (20, 20):
                cache_per_seq = os.path.join(out_dir, ".ism_cache_per_seq.npy")
                if os.path.isfile(cache_per_seq):
                    per_seq = np.load(cache_per_seq, mmap_mode="r")
                else:
                    raise SystemExit(
                        f"per_seq missing for {out_dir}; cannot plot distributions. "
                        f"Expected cse_results.npz (with per_seq) or {cache_per_seq}."
                    )
            if per_seq.size == 0:
                raise SystemExit(f"per_seq is empty for {out_dir}; cannot plot distributions.")
            if any(k is None for k in keep):
                raise SystemExit(
                    f"Task alignment produced missing tasks for {out_dir}; distributions require per-task presence (use --tasks_mode strict or select tasks)."
                )
            keep_i = [int(k) for k in keep if k is not None]
            if keep_i and max(keep_i) >= int(per_seq.shape[1]):
                raise SystemExit(
                    f"per_seq task dimension mismatch for {out_dir}: per_seq.shape={tuple(per_seq.shape)} "
                    f"but selected task indices={keep_i}."
                )
            per_seq = per_seq[:, keep_i, :, :]
            tasks_sel = list(task_names)

            if explicit_pairs:
                pairs = explicit_pairs
            else:
                from_aas = [s.strip().upper() for s in str(args.dist_from).split(",") if s.strip()]
                pick_kind = "controlled" if "controlled" in kinds else kinds[0]
                pick_mat = _get_mat(data, pick_kind)[keep][0] if keep else _get_mat(data, pick_kind)[0]
                pairs = _select_pairs_auto(
                    pick_mat,
                    aa20=aa20,
                    from_aas=from_aas,
                    direction=str(args.dist_direction),
                    k=int(args.dist_k),
                    aa_to_idx=aa_to_idx,
                )

            for kind in kinds:
                tag = "pairs" if explicit_pairs else "auto"
                out_path = os.path.join(
                    out_dir,
                    f"delta_dist_{'+'.join(tasks_sel)}_{kind}_{str(args.dist_style)}_{tag}.png",
                )
                _plot_pair_distributions(
                    out_path=out_path,
                    per_seq=per_seq,
                    tasks=tasks_sel,
                    pairs=pairs,
                    kind=kind,
                    style=str(args.dist_style),
                    aa_to_idx=aa_to_idx,
                    dpi=int(args.dpi),
                )
        return None

    if args.what == "heatmap":
        _do_heatmap()
        return 0

    if args.what == "compare":
        _do_compare()
        return 0

    if args.what == "intervenability":
        _do_intervenability()
        return 0

    if args.what == "topk":
        _do_topk()
        return 0

    if args.what == "dist":
        _do_dist()
        return 0

    if args.what == "panel":
        _do_panel()
        return 0

    if args.what == "all":
        _do_heatmap()
        _do_compare()
        _do_intervenability()
        _do_topk()
        # In "all" mode:
        # - If --pairs is provided, dist uses it.
        # - Otherwise dist auto-selects based on --dist_from/--dist_k/--dist_direction.
        _do_dist()
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
