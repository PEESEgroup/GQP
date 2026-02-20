from dataclasses import dataclass, field
from typing import List
import random
import numpy as np
import torch
import warnings


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    dev_str = str(device_str or "cpu")
    try:
        dev = torch.device(dev_str)
    except Exception:
        warnings.warn(f"Invalid device '{device_str}', fallback to CPU.")
        return torch.device("cpu")
    if dev.type == "cuda" and not torch.cuda.is_available():
        warnings.warn(f"CUDA '{dev_str}' requested but CUDA unavailable; fallback to CPU.")
        return torch.device("cpu")
    return dev


@dataclass
class TrainConfig:
    task_type: str = "classification"  # "classification" | "regression"

    cls_hidden: int = 128
    cls_dropout: float = 0.0
    cls_layers: int = 2

    attn_temperature: float = 0.3
    attn_topk: int = 0
    attn_entropy_lambda: float = 0.0

    attn_heads: int = 1
    attn_activation: str = "softmax"
    gated: bool = False
    gate_stopgrad: bool = False
    attn_learn_temp: bool = False
    pool_concat: bool = False

    pool_type: str = "attn"
    prompt_tokens: int = 1

    lr: float = 2e-5
    weight_decay: float = 5e-5
    # Optional: separate LR for backbone and head when train_backbone is enabled (>0 enables param groups)
    backbone_lr: float = 0.0
    head_lr: float = 0.0
    epochs: int = 30
    batch_size: int = 16
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir: str = "runs/gqp"
    train_subset_pct: float = 100.0

    use_tqdm: bool = True
    use_rich: bool = True
    tqdm_update_every: int = 1
    token_prefetch: bool = True

    max_grad_norm: float = 1.0
    lr_scheduler: str = "cosine_warmup"
    warmup_ratio: float = 0.1
    warmup_steps: int = 0
    min_lr: float = 1e-6
    # Validation frequency during training (in epochs). 0 disables val during training.
    val_every: int = 1
    early_stop_patience: int = 5
    early_stop_metric: str = "balanced_accuracy"

    prompt_ortho_lambda: float = 0.0
    attn_sparse_lambda: float = 0.0
    attn_smooth_lambda: float = 0.0

    amp: bool = False
    amp_dtype: str = "bf16"

    loss: str = "bce"
    focal_gamma: float = 2.0
    alpha_pos: float = 0.5
    cb_beta: float = 0.9999
    balanced_batch: bool = False

    uniform_sample_by: str = "none"
    uniform_bins: int = 5
    uniform_strict: bool = True
    steps_per_epoch: int = 0

    r_drop_alpha: float = 0.0
    swa_start: int = 0
    swa_lr: float = 1e-3

    esm_backend: str = "hf"
    esm_model: str = "facebook/esm2_t33_650M_UR50D"
    esm_arch: str = "auto"
    esm_cache_dir: str = "cache/gqp_tokens"
    esm_embed_batch_size: int = 4
    esm_fp16: bool = False
    esm_max_len: int = 512
    esm_use_input_embedding_only: bool = False

    train_backbone: bool = False
    backbone_freeze_epochs: int = 0  # Number of initial epochs to keep backbone frozen in train_backbone mode.
    # LoRA tuning for lightweight adaptation without fully unfreezing the backbone.
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: str = "auto"
    lora_bias: str = "none"

    # Data augmentation / mixup
    aug_random_replace_prob: float = 0.0
    aug_random_mask_prob: float = 0.0
    mixup_alpha: float = 0.0

    # Multi-task support / extra features
    num_tasks: int = 1
    use_extra_features: bool = False
    extra_feature_hidden: int = 32

    # Multi-task mode, task names, and optional task-balanced sampling
    multitask_mode: str = "none"  # "none": single head; "joint": shared backbone + one CLS head per task
    task_names: List[str] = field(default_factory=lambda: ["hemo", "nf", "sol"])
    balance_tasks: bool = False

    # Optional: save attention heatmaps on validation samples during training
    save_val_attn: str = ""
    save_val_attn_idx: int = 0
    save_val_attn_dir: str = ""
    save_val_attn_count: int = 0

    # Backbone initialization checkpoint (loads only backbone weights, useful for continued prompt tuning)
    init_backbone_path: str = ""
    init_backbone_best: bool = False
    init_backbone_strict: bool = False


__all__ = ["TrainConfig", "set_seed", "resolve_device"]
