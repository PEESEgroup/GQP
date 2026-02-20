from .config import TrainConfig, set_seed, resolve_device
from .data import (
    decode_input_ids,
    prepare_from_npz,
    load_jsonl_sequences,
    load_jsonl_multitask,
    load_jsonl_regression,
    load_jsonl_multitask_regression,
)
from .evaluation import evaluate_attn_mlp, evaluate_attn_mlp_regression, fit_temperature_and_threshold
from .io import load_checkpoint, save_checkpoint
from .models import End2EndClassifier
from .training import train_attn_mlp


def train_gqp(*args, **kwargs):
    return train_attn_mlp(*args, **kwargs)


def evaluate_gqp(*args, **kwargs):
    return evaluate_attn_mlp(*args, **kwargs)


def evaluate_gqp_regression(*args, **kwargs):
    return evaluate_attn_mlp_regression(*args, **kwargs)


__all__ = [
    "TrainConfig",
    "set_seed",
    "resolve_device",
    "decode_input_ids",
    "prepare_from_npz",
    "load_jsonl_sequences",
    "load_jsonl_multitask",
    "load_jsonl_regression",
    "load_jsonl_multitask_regression",
    "End2EndClassifier",
    "train_gqp",
    "evaluate_gqp",
    "evaluate_gqp_regression",
    "train_attn_mlp",
    "evaluate_attn_mlp",
    "evaluate_attn_mlp_regression",
    "load_checkpoint",
    "save_checkpoint",
    "fit_temperature_and_threshold",
]
