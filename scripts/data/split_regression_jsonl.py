#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert regression CSV(s) in `data/` into the JSONL schema used by this repo.

Input CSV format (header required):
  Sequence,Score

Output JSONL (one per line):
  {"sequence": "...", "task": "pe", "label": -61.87}

By default the split is deterministic and streaming (hash-based), so it works
for large CSVs without loading everything into RAM.

Examples:
  # One dataset per plastic (recommended for single-task regression)
  python csv_to_jsonl_regression.py --in_dir data --out_root data_jsonl --tasks PE,PP,PET

  # Joint multi-task JSONL with {"labels": {...}} (for multitask regression)
  python csv_to_jsonl_regression.py --mode joint --in_dir data --out_root data_jsonl --tasks PE,PP,PET --out_task plastics
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple


def _hash01(text: str, seed: int) -> float:
    h = hashlib.blake2b(digest_size=8)
    h.update(str(seed).encode("utf-8"))
    h.update(b"\0")
    h.update(text.encode("utf-8", errors="ignore"))
    u = int.from_bytes(h.digest(), byteorder="big", signed=False)
    return u / float(2**64)


def _norm_task(name: str) -> str:
    return "".join(ch.lower() for ch in (name or "").strip() if ch.isalnum())


@dataclass
class _Counts:
    train: int = 0
    val: int = 0
    bad: int = 0


def _ensure_output_paths(out_dir: str, overwrite: bool) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(out_dir, "train.jsonl")
    val_path = os.path.join(out_dir, "val.jsonl")
    if not overwrite:
        for p in (train_path, val_path):
            if os.path.exists(p):
                raise FileExistsError(f"Refusing to overwrite existing file: {p} (pass --overwrite)")
    return train_path, val_path


def _convert_single_csv(
    csv_path: str,
    task: str,
    out_dir: str,
    val_ratio: float,
    seed: int,
    overwrite: bool,
    max_rows: int = 0,
) -> _Counts:
    train_path, val_path = _ensure_output_paths(out_dir, overwrite=overwrite)
    counts = _Counts()

    with open(csv_path, "r", encoding="utf-8", newline="") as f_in, open(
        train_path, "w", encoding="utf-8"
    ) as f_tr, open(val_path, "w", encoding="utf-8") as f_va:
        reader = csv.DictReader(f_in)
        if not reader.fieldnames or "Sequence" not in reader.fieldnames or "Score" not in reader.fieldnames:
            raise ValueError(f"CSV must have header with 'Sequence' and 'Score': {csv_path}")

        seen = 0
        for row in reader:
            if max_rows and seen >= max_rows:
                break
            seq = (row.get("Sequence") or "").strip()
            try:
                score = float(row.get("Score"))
            except Exception:
                counts.bad += 1
                continue
            if not seq or not math.isfinite(score):
                counts.bad += 1
                continue
            seen += 1

            rec = {"sequence": seq, "task": task, "label": float(score)}
            is_val = _hash01(seq, seed) < val_ratio
            if is_val:
                f_va.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts.val += 1
            else:
                f_tr.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts.train += 1

    return counts


def _iter_csv_rows(csv_path: str, max_rows: int = 0) -> Iterable[Tuple[str, float]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f_in:
        reader = csv.DictReader(f_in)
        if not reader.fieldnames or "Sequence" not in reader.fieldnames or "Score" not in reader.fieldnames:
            raise ValueError(f"CSV must have header with 'Sequence' and 'Score': {csv_path}")
        seen = 0
        for row in reader:
            if max_rows and seen >= max_rows:
                break
            seq = (row.get("Sequence") or "").strip()
            try:
                score = float(row.get("Score"))
            except Exception:
                continue
            if not seq or not math.isfinite(score):
                continue
            seen += 1
            yield seq, float(score)


def _convert_joint(
    task_to_csv: Dict[str, str],
    out_dir: str,
    val_ratio: float,
    seed: int,
    overwrite: bool,
    max_rows: int = 0,
) -> _Counts:
    train_path, val_path = _ensure_output_paths(out_dir, overwrite=overwrite)
    counts = _Counts()

    with open(train_path, "w", encoding="utf-8") as f_tr, open(val_path, "w", encoding="utf-8") as f_va:
        for task, csv_path in task_to_csv.items():
            for seq, score in _iter_csv_rows(csv_path, max_rows=max_rows):
                rec = {"sequence": seq, "labels": {task: float(score)}}
                is_val = _hash01(seq, seed) < val_ratio
                if is_val:
                    f_va.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counts.val += 1
                else:
                    f_tr.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    counts.train += 1

    return counts


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in_dir", type=str, default="data", help="Input directory containing *.csv (default: data)")
    ap.add_argument("--out_root", type=str, default="data_jsonl", help="Output root dir (default: data_jsonl)")
    ap.add_argument("--tasks", type=str, default="PE,PP,PET", help="CSV basenames (comma-separated), default: PE,PP,PET")
    ap.add_argument("--val_ratio", type=float, default=0.2, help="Validation split ratio (default: 0.2)")
    ap.add_argument("--seed", type=int, default=42, help="Split seed (default: 42)")
    ap.add_argument("--mode", type=str, default="single", choices=["single", "joint"],
                    help="single: one JSONL dataset per task; joint: one multi-task JSONL with labels dict")
    ap.add_argument("--out_task", type=str, default="plastics",
                    help="Output subdir name for --mode joint (default: plastics)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    ap.add_argument("--max_rows", type=int, default=0, help="Only convert first N rows per CSV (0=all)")
    args = ap.parse_args(list(argv) if argv is not None else None)

    val_ratio = float(args.val_ratio)
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("--val_ratio must be in (0,1)")

    tasks_raw = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
    if not tasks_raw:
        raise ValueError("No tasks provided (use --tasks)")
    tasks = [_norm_task(t) for t in tasks_raw]
    if any(not t for t in tasks):
        raise ValueError(f"Invalid task names: {tasks_raw}")

    in_dir = str(args.in_dir)
    out_root = str(args.out_root)

    if args.mode == "joint":
        task_to_csv: Dict[str, str] = {}
        for t_raw, t in zip(tasks_raw, tasks):
            csv_path = os.path.join(in_dir, f"{t_raw}.csv")
            if not os.path.isfile(csv_path):
                raise FileNotFoundError(f"Not found: {csv_path}")
            task_to_csv[t] = csv_path
        out_dir = os.path.join(out_root, _norm_task(args.out_task))
        counts = _convert_joint(
            task_to_csv,
            out_dir,
            val_ratio=val_ratio,
            seed=int(args.seed),
            overwrite=bool(args.overwrite),
            max_rows=int(args.max_rows or 0),
        )
        print(f"[joint] out={out_dir} train={counts.train} val={counts.val} bad={counts.bad}")
        return 0

    for t_raw, t in zip(tasks_raw, tasks):
        csv_path = os.path.join(in_dir, f"{t_raw}.csv")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Not found: {csv_path}")
        out_dir = os.path.join(out_root, t)
        counts = _convert_single_csv(
            csv_path,
            task=t,
            out_dir=out_dir,
            val_ratio=val_ratio,
            seed=int(args.seed),
            overwrite=bool(args.overwrite),
            max_rows=int(args.max_rows or 0),
        )
        print(f"[single] task={t} out={out_dir} train={counts.train} val={counts.val} bad={counts.bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
