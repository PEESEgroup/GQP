#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert NPZ classification splits to JSONL for GQP training/evaluation.

Input:
  {data_root}/{task}/train.npz
  {data_root}/{task}/val.npz
  {data_root}/{task}/test.npz

Output:
  {out_dir}/train.jsonl
  {out_dir}/val.jsonl
  {out_dir}/test.jsonl
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gqp.data import prepare_from_npz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    prepare_from_npz(args.data_root, args.task, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
