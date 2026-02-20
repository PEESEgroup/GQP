import json
import os
import warnings
from typing import Any, Dict, List, Tuple

import torch

from ..config import TrainConfig, resolve_device
from ..models import End2EndClassifier
from ..deps import HAVE_RICH, console

PRIMARY_LAST_CKPT = "gqp_model.pt"
PRIMARY_BEST_CKPT = "gqp_model_best.pt"
LEGACY_LAST_CKPTS = ("attn_mlp.pt", "gqp.pt")
LEGACY_BEST_CKPTS = ("attn_mlp_best.pt", "gqp_best.pt")


def _first_existing(paths: List[str]) -> str:
    for p in paths:
        if os.path.isfile(p):
            return p
    return ""


def _best_checkpoint_path(path: str) -> str:
    return os.path.join(path, PRIMARY_BEST_CKPT)


def _best_summary_path(path: str) -> str:
    return os.path.join(path, "best_summary.json")


def _write_best_summary(path: str, epoch: int, metric: str, score: float, checkpoint_name: str):
    meta = {"epoch": int(epoch), "metric": str(metric), "score": float(score), "checkpoint": checkpoint_name}
    with open(_best_summary_path(path), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _load_best_summary(path: str) -> Dict[str, Any]:
    meta_path = _best_summary_path(path)
    if not os.path.isfile(meta_path):
        return {}
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        warnings.warn(f"Failed to load best_summary.json: {e}")
        return {}


def persist_best_checkpoint(output_dir: str, state_dict: Dict[str, Any], epoch: int, metric: str, score: float) -> str:
    ckpt_path = _best_checkpoint_path(output_dir)
    torch.save(state_dict, ckpt_path)
    _write_best_summary(output_dir, epoch, metric, score, os.path.basename(ckpt_path))
    return ckpt_path


def save_checkpoint(path: str, net: End2EndClassifier, cfg: TrainConfig):
    os.makedirs(path, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(path, PRIMARY_LAST_CKPT))
    with open(os.path.join(path, "train_cfg.json"), "w") as f:
        json.dump(cfg.__dict__, f)
    print(f"[save] checkpoint -> {path}")


def load_checkpoint(path: str, prefer_best: bool = False) -> Tuple[End2EndClassifier, TrainConfig, List[str]]:
    with open(os.path.join(path, "train_cfg.json"), "r") as f:
        d = json.load(f)
    cfg = TrainConfig(**d)
    device = resolve_device(cfg.device)
    cfg.device = str(device)
    net = End2EndClassifier(cfg, device)
    last_candidates = [os.path.join(path, PRIMARY_LAST_CKPT)] + [os.path.join(path, n) for n in LEGACY_LAST_CKPTS]
    best_candidates = [os.path.join(path, PRIMARY_BEST_CKPT)] + [os.path.join(path, n) for n in LEGACY_BEST_CKPTS]
    ckpt_path = _first_existing(last_candidates) or last_candidates[0]
    best_summary = None
    if prefer_best:
        candidate = _first_existing(best_candidates)
        summary = _load_best_summary(path)
        if summary and candidate:
            ckpt_path = candidate
            best_summary = summary
        else:
            warnings.warn(f"Requested best checkpoint but not found; falling back to {os.path.basename(ckpt_path)}.")
    elif not os.path.isfile(ckpt_path):
        candidate = _first_existing(best_candidates)
        if candidate:
            ckpt_path = candidate
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"No checkpoint found in {path}. Tried: {last_candidates + best_candidates}")
    sd = torch.load(ckpt_path, map_location="cpu")
    try:
        net.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        # Backward compatibility for older checkpoints whose backbone state_dict
        # may miss keys after upstream HF model definition updates.
        warnings.warn(f"Strict checkpoint load failed, falling back to strict=False: {e}")
        net.load_state_dict(sd, strict=False)
    net.to(device)
    setattr(cfg, "_checkpoint_path", ckpt_path)
    if best_summary:
        best_summary["checkpoint_abspath"] = ckpt_path
        setattr(cfg, "_best_summary", best_summary)
        metric_name = best_summary.get("metric", cfg.early_stop_metric)
        score_val = best_summary.get("score", None)
        epoch_val = best_summary.get("epoch", "?")
        score_txt = f"{float(score_val):.4f}" if isinstance(score_val, (int, float)) else str(score_val)
        msg = f"Loading best checkpoint (epoch {epoch_val} | {metric_name}={score_txt}) from {ckpt_path}"
        if HAVE_RICH and console is not None:
            console.print(f"[cyan]{msg}[/cyan]")
        else:
            print(f"[info] {msg}")
    return net, cfg, []


__all__ = [
    "persist_best_checkpoint",
    "save_checkpoint",
    "load_checkpoint",
    "_best_checkpoint_path",
    "_best_summary_path",
]
