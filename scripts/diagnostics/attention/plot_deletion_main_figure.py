#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build the attention deletion faithfulness panel.

Input:
  outputs/attention_deletion_strategy_search/strategy_search_rows.json

Output:
  - deletion_faithfulness_panel.png
  - deletion_faithfulness_panel.pdf
  - deletion_faithfulness_table.csv
  - deletion_faithfulness_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt  # type: ignore

    plt.switch_backend("Agg")
except Exception as e:
    raise RuntimeError("matplotlib is required") from e


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _is_high(strategy: str) -> bool:
    return strategy.startswith("high_")


def _mean(vals: List[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(arr.mean())


def _pick_high_strategy(rows: List[dict], task: str, target_metric: str) -> str:
    cand = [r for r in rows if r.get("task") == task and r.get("subset") == "all" and _is_high(str(r.get("strategy", "")))]
    by_s: Dict[str, List[float]] = defaultdict(list)
    for r in cand:
        by_s[str(r["strategy"])].append(float(r.get(target_metric, float("nan"))))
    if not by_s:
        return "high_mean_topk"
    best = max(by_s.items(), key=lambda kv: _mean(kv[1]))
    return best[0]


def _collect_curve(rows: List[dict], task: str, strategy: str, metric: str) -> Tuple[List[float], List[float]]:
    sub = [
        r
        for r in rows
        if r.get("task") == task
        and r.get("subset") == "all"
        and str(r.get("strategy")) == strategy
        and int(r.get("rep", -1)) == -1
    ]
    sub = sorted(sub, key=lambda r: float(r.get("fraction", 0.0)))
    x = [float(r.get("fraction", 0.0)) for r in sub]
    y = [float(r.get(metric, float("nan"))) for r in sub]
    return x, y


def _to_map(xs: List[float], ys: List[float]) -> Dict[float, float]:
    return {float(x): float(y) for x, y in zip(xs, ys)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows_json", type=str, default="outputs/attention_deletion_strategy_search/strategy_search_rows.json")
    p.add_argument("--out_dir", type=str, default="outputs/attention_deletion_strategy_search/deletion_faithfulness")
    p.add_argument("--high_target", type=str, default="acc_drop", choices=["acc_drop", "f1_drop", "auroc_drop"])
    args = p.parse_args()

    rows = json.load(open(args.rows_json, "r", encoding="utf-8"))
    rows = [r for r in rows if r.get("subset") == "all"]

    tasks = sorted({str(r["task"]) for r in rows})
    metrics = ["acc_drop", "f1_drop", "auroc_drop"]
    metric_title = {
        "acc_drop": "Accuracy Drop",
        "f1_drop": "F1 Drop",
        "auroc_drop": "AUROC Drop",
    }

    high_by_task: Dict[str, str] = {}
    for t in tasks:
        high_by_task[t] = _pick_high_strategy(rows, t, args.high_target)

    _ensure_dir(args.out_dir)

    # Tabular summary for downstream reporting.
    table_rows: List[Dict[str, object]] = []
    for t in tasks:
        for m in metrics:
            xh, yh = _collect_curve(rows, t, high_by_task[t], m)
            xr, yr = _collect_curve(rows, t, "random", m)
            xl, yl = _collect_curve(rows, t, "low_mean_topk", m)
            mh, mr, ml = _to_map(xh, yh), _to_map(xr, yr), _to_map(xl, yl)
            common = sorted(set(mh) & set(mr) & set(ml))
            if not common:
                continue
            fmax = common[-1]
            table_rows.append(
                {
                    "task": t,
                    "metric": m,
                    "high_strategy": high_by_task[t],
                    "fraction_max": fmax,
                    "high_drop_fmax": mh[fmax],
                    "random_drop_fmax": mr[fmax],
                    "low_drop_fmax": ml[fmax],
                    "high_minus_random_fmax": mh[fmax] - mr[fmax],
                    "high_minus_low_fmax": mh[fmax] - ml[fmax],
                    "high_drop_mean": _mean([mh[k] for k in common]),
                    "random_drop_mean": _mean([mr[k] for k in common]),
                    "low_drop_mean": _mean([ml[k] for k in common]),
                }
            )

    with open(os.path.join(args.out_dir, "deletion_faithfulness_table.csv"), "w", newline="", encoding="utf-8") as f:
        if table_rows:
            w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
            w.writeheader()
            w.writerows(table_rows)

    summary = {
        "high_target": args.high_target,
        "high_strategy_by_task": high_by_task,
        "n_rows": len(rows),
        "tasks": tasks,
    }
    with open(os.path.join(args.out_dir, "deletion_faithfulness_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Panel layout: rows=metrics, cols=tasks.
    nrows = len(metrics)
    ncols = len(tasks)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows), sharex=False)
    if nrows == 1:
        axes = np.asarray([axes])
    if ncols == 1:
        axes = axes[:, None]

    c_high = "#C93735"
    c_rand = "#333A8C"
    c_low = "#198754"

    for ci, t in enumerate(tasks):
        for ri, m in enumerate(metrics):
            ax = axes[ri, ci]
            xh, yh = _collect_curve(rows, t, high_by_task[t], m)
            xr, yr = _collect_curve(rows, t, "random", m)
            xl, yl = _collect_curve(rows, t, "low_mean_topk", m)

            ax.plot(xh, yh, marker="o", color=c_high, linewidth=2.0, label=f"high ({high_by_task[t]})")
            ax.plot(xr, yr, marker="o", color=c_rand, linewidth=1.8, label="random")
            ax.plot(xl, yl, marker="o", color=c_low, linewidth=1.8, label="low")

            ax.set_xlabel("Deletion Fraction")
            if ci == 0:
                ax.set_ylabel(metric_title[m])
            ax.grid(alpha=0.25, linewidth=0.6)
            if ri == 0:
                ax.set_title(t)

            # annotate final fraction delta
            mh, mr, ml = _to_map(xh, yh), _to_map(xr, yr), _to_map(xl, yl)
            common = sorted(set(mh) & set(mr) & set(ml))
            if common:
                fmax = common[-1]
                txt = f"@{fmax:.2f}: H-R={mh[fmax]-mr[fmax]:+.3f}, H-L={mh[fmax]-ml[fmax]:+.3f}"
                ax.text(0.01, 0.02, txt, transform=ax.transAxes, fontsize=8, va="bottom", ha="left")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    png_path = os.path.join(args.out_dir, "deletion_faithfulness_panel.png")
    pdf_path = os.path.join(args.out_dir, "deletion_faithfulness_panel.pdf")
    fig.savefig(png_path, dpi=260)
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"[deletion_faithfulness] done -> {args.out_dir}")


if __name__ == "__main__":
    main()
