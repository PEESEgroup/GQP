import json
import os
import re
from typing import Any, Dict, List, Tuple

import numpy as np

ID_TO_TOKEN = {
    0: "[PAD]", 1: "[UNK]", 2: "[CLS]", 3: "[SEP]", 4: "[MASK]",
    5: "L", 6: "A", 7: "G", 8: "V", 9: "E", 10: "S", 11: "I", 12: "K", 13: "R",
    14: "D", 15: "T", 16: "P", 17: "N", 18: "Q", 19: "F", 20: "Y", 21: "M",
    22: "H", 23: "C", 24: "W", 25: "X", 26: "U", 27: "B", 28: "Z", 29: "O",
}
SPECIAL_TOKENS = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}


def decode_input_ids(token_ids: np.ndarray) -> str:
    seq = []
    for idx in token_ids:
        token = ID_TO_TOKEN.get(int(idx))
        if token is None:
            continue
        if token == "[PAD]":
            break
        if token in SPECIAL_TOKENS:
            continue
        seq.append(token)
    return "".join(seq)


def prepare_from_npz(data_root: str, task: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for split in ("train", "val", "test"):
        npz_path = os.path.join(data_root, task, f"{split}.npz")
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"Not found: {npz_path}")
        with np.load(npz_path) as data:
            inputs = data["inputs"]
            labels = data["labels"]

        labels = labels.astype(np.float32)
        if labels.ndim == 1:
            labels = labels[:, None]

        n_ok = 0
        out_path = os.path.join(out_dir, f"{split}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for tokrow, labrow in zip(inputs, labels):
                seq = decode_input_ids(tokrow)
                if not seq:
                    continue
                y = float(labrow[0])
                if not np.isfinite(y) or (y < 0 and y != -100) or (y > 1):
                    continue
                if y == -100:
                    continue
                gt = "True" if y >= 0.5 else "False"
                f.write(json.dumps({"sequence": seq, "task": task, "label": gt}, ensure_ascii=False) + "\n")
                n_ok += 1
        print(f"[prepare] {split}: {n_ok} examples -> {out_path}")


# Task-name normalization and alias mapping (e.g., hemo/Hemolysis, nf/Nonfouling).

def _normalize_task_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").strip().lower())


def _canonical_task_key(name: str) -> str:
    TASK_ALIAS_TO_CANONICAL = {
        "hemo": "hemolysis",
        "hemolysis": "hemolysis",
        "nf": "nonfouling",
        "nonfouling": "nonfouling",
        "sol": "solubility",
        "solubility": "solubility",
    }
    norm = _normalize_task_name(name)
    return TASK_ALIAS_TO_CANONICAL.get(norm, norm)


def load_jsonl_sequences(jsonl_path: str) -> Tuple[List[str], np.ndarray]:
    """
    Single-task JSONL:
      {"sequence": "...", "label": "True"/"False"/1/0}
    Returns labels with shape: (N,)
    """
    seqs = []
    labels = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            seq = (r.get("sequence") or "").strip()
            if not seq:
                continue
            lab = r["label"] if "label" in r else r.get("ground_truth", r.get("response"))
            y = 1 if lab == "True" or lab is True or lab == 1 else 0
            seqs.append(seq)
            labels.append(y)
    if not seqs:
        raise ValueError(f"No usable sequences in {jsonl_path}")
    return seqs, np.asarray(labels, dtype=np.int64)


def load_jsonl_multitask(jsonl_path: str, task_names: List[str]) -> Tuple[List[str], np.ndarray]:
    """
    Multi-task JSONL:
      {"sequence": "...", "labels": {"hemo": 1, "nf": 0, "sol": -1, ...}}
    Missing task labels can be omitted and are set to -1.
    Returns:
      seqs: List[str]
      labels: (N, T) int64, values in {0, 1, -1}
    """
    seqs = []
    labs = []
    task_keys = [_canonical_task_key(t) for t in task_names]

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            seq = (r.get("sequence") or "").strip()
            if not seq:
                continue
            lab_dict_raw: Dict[str, Any] = r.get("labels", {})
            lab_dict = {_canonical_task_key(k): v for k, v in lab_dict_raw.items()}
            row = []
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


def load_jsonl_regression(jsonl_path: str) -> Tuple[List[str], np.ndarray]:
    """
    Single-task regression JSONL:
      {"sequence": "...", "label": <float>}
    Returns labels with shape: (N,) float32
    """
    seqs: List[str] = []
    labels: List[float] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            seq = (r.get("sequence") or "").strip()
            if not seq:
                continue
            raw = None
            for k in ("label", "score", "target", "y", "value"):
                if k in r:
                    raw = r.get(k)
                    break
            if raw is None:
                continue
            try:
                y = float(raw)
            except Exception:
                continue
            if not np.isfinite(y):
                continue
            seqs.append(seq)
            labels.append(y)
    if not seqs:
        raise ValueError(f"No usable sequences in {jsonl_path}")
    return seqs, np.asarray(labels, dtype=np.float32)


def load_jsonl_multitask_regression(jsonl_path: str, task_names: List[str]) -> Tuple[List[str], np.ndarray]:
    """
    Multi-task regression JSONL:
      {"sequence": "...", "labels": {"pe": -1.2, "pp": 3.4, ...}}
    Missing task labels can be omitted and are set to NaN.
    Returns:
      seqs: List[str]
      labels: (N, T) float32, with missing entries as NaN
    """
    seqs: List[str] = []
    labs: List[List[float]] = []
    task_keys = [_canonical_task_key(t) for t in task_names]

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            seq = (r.get("sequence") or "").strip()
            if not seq:
                continue
            lab_dict_raw: Dict[str, Any] = r.get("labels", {})
            lab_dict = {_canonical_task_key(k): v for k, v in lab_dict_raw.items()}
            row: List[float] = []
            for t in task_keys:
                v = lab_dict.get(t, None)
                if v is None:
                    row.append(float("nan"))
                else:
                    try:
                        fv = float(v)
                    except Exception:
                        fv = float("nan")
                    row.append(fv)
            seqs.append(seq)
            labs.append(row)
    if not seqs:
        raise ValueError(f"No usable sequences in {jsonl_path}")
    labels_arr = np.asarray(labs, dtype=np.float32)
    valid_per_task = np.isfinite(labels_arr).sum(axis=0)
    if np.any(valid_per_task == 0):
        missing = [task_names[i] for i, c in enumerate(valid_per_task) if c == 0]
        raise ValueError(
            f"No usable labels for tasks {missing} in {jsonl_path}. "
            f"Check task names or label keys."
        )
    return seqs, labels_arr


__all__ = [
    "decode_input_ids",
    "prepare_from_npz",
    "load_jsonl_sequences",
    "load_jsonl_multitask",
    "load_jsonl_regression",
    "load_jsonl_multitask_regression",
    "_canonical_task_key",
]
