import json
import math
import os
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .augmentation import augment_batch
from .losses import (
    FocalLoss,
    class_balanced_weight,
    flatten_valid_for_focal,
    masked_bce_with_logits,
    masked_huber,
    masked_mae,
    masked_mse,
)
from .sampling import _balanced_batches_indices_by_task_multi, _compute_groups, batches_token
from .utils import epoch_summary_table, sanitize_grads, sanitize_params, safe_pos_weight, write_csv_header, write_csv_row
from ..config import TrainConfig, resolve_device, set_seed
from ..deps import HAVE_MPL, HAVE_RICH, HAVE_TQDM, plt, console, tqdm
from ..evaluation.metrics import attn_sparsity_from_entropy
from ..io import persist_best_checkpoint
from ..models import End2EndClassifier


def _prepare_cfg_tasks(cfg: TrainConfig, y: np.ndarray, y_val: np.ndarray):
    if y.ndim == 1:
        num_tasks = 1
    else:
        num_tasks = y.shape[1]
    if cfg.num_tasks != num_tasks:
        cfg.num_tasks = num_tasks

    if cfg.num_tasks <= 1:
        cfg.task_names = ["task"]
    else:
        if not getattr(cfg, "task_names", None):
            cfg.task_names = [f"task{i}" for i in range(cfg.num_tasks)]
        else:
            names = list(cfg.task_names)
            if len(names) < cfg.num_tasks:
                names = names + [f"task{i}" for i in range(len(names), cfg.num_tasks)]
            cfg.task_names = names[:cfg.num_tasks]

    task_type = str(getattr(cfg, "task_type", "classification") or "classification").lower()
    if task_type == "regression":
        y = y.astype(np.float32, copy=False)
        y_val = y_val.astype(np.float32, copy=False)
    else:
        y = y.astype(np.int64, copy=False)
        y_val = y_val.astype(np.int64, copy=False)
    return y, y_val


def train_attn_mlp(
    train_seqs: List[str],
    y: np.ndarray,
    val_seqs: List[str],
    y_val: np.ndarray,
    cfg: TrainConfig,
):
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    cfg.device = str(device)

    y, y_val = _prepare_cfg_tasks(cfg, y, y_val)

    net = End2EndClassifier(cfg, device).to(device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32, device=device)

    freeze_epochs = max(0, int(getattr(cfg, "backbone_freeze_epochs", 0) or 0))
    stage_backbone = bool(cfg.train_backbone and freeze_epochs > 0)
    backbone_frozen = False

    def _freeze_backbone_for_warmup():
        nonlocal backbone_frozen
        if hasattr(net.backbone, "_freeze_backbone_params"):
            net.backbone._freeze_backbone_params(keep_lora=False)
        else:
            for p in net.backbone.model.parameters():
                p.requires_grad = False
        net.backbone.model.eval()
        backbone_frozen = True

    def _unfreeze_backbone_after_warmup():
        nonlocal backbone_frozen
        for p in net.backbone.model.parameters():
            p.requires_grad = True
        net.backbone.model.train()
        backbone_frozen = False

    if stage_backbone:
        _freeze_backbone_for_warmup()
        msg = f"[train] backbone frozen for first {freeze_epochs} epoch(s); warming up prompt pooling / classifier only."
        if HAVE_RICH and console is not None:
            console.log(msg)
        else:
            print(msg)

    rng = np.random.default_rng(cfg.seed + 123)

    lengths = np.array([len(s) for s in train_seqs], dtype=np.float32)
    length_mask = lengths.reshape(-1, 1)
    groups = _compute_groups(y, length_mask, by=getattr(cfg, "uniform_sample_by", "none"),
                             bins=getattr(cfg, "uniform_bins", 5))
    steps_per_epoch = int(getattr(cfg, "steps_per_epoch", 0) or math.ceil(len(y) / cfg.batch_size))
    total_train_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(cfg.warmup_steps or (cfg.warmup_ratio * total_train_steps))
    if cfg.lr_scheduler in {"cosine_warmup", "linear_warmup"}:
        if warmup_steps <= 0:
            warmup_steps = max(1, int(0.05 * total_train_steps))
        warmup_steps = min(warmup_steps, total_train_steps)

    task_type = str(getattr(cfg, "task_type", "classification") or "classification").lower()
    is_reg = task_type == "regression"
    logit_clip = 30.0 if not is_reg else 1e6

    if is_reg:
        loss_name = str(getattr(cfg, "loss", "mse") or "mse").lower()
        if loss_name in {"bce", "focal", "cb_focal"}:
            loss_name = "mse"
        cfg.loss = loss_name

        if loss_name == "mae":
            criterion_fn = masked_mae
            val_criterion_fn = masked_mae
        elif loss_name == "huber":
            delta = float(getattr(cfg, "huber_delta", 1.0) or 1.0)

            def criterion_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return masked_huber(logits, targets, delta=delta)

            def val_criterion_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return masked_huber(logits, targets, delta=delta)
        else:
            criterion_fn = masked_mse
            val_criterion_fn = masked_mse
    else:
        if cfg.loss == "bce":
            pos_w = safe_pos_weight(y.astype(np.float32))
            pos_weight_tensor = torch.tensor(pos_w, device=device)

            def criterion_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return masked_bce_with_logits(logits, targets, pos_weight_tensor)

        elif cfg.loss == "focal":
            focal = FocalLoss(gamma=cfg.focal_gamma, alpha=cfg.alpha_pos, reduction="mean")

            def criterion_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                logits_flat, targets_flat = flatten_valid_for_focal(logits, targets)
                if targets_flat.numel() == 0:
                    return torch.zeros([], device=logits.device)
                return focal(logits_flat, targets_flat)

        else:
            alpha_pos, _ = class_balanced_weight(y.astype(np.float32), beta=cfg.cb_beta)
            focal = FocalLoss(gamma=cfg.focal_gamma, alpha=float(alpha_pos), reduction="mean")

            def criterion_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                logits_flat, targets_flat = flatten_valid_for_focal(logits, targets)
                if targets_flat.numel() == 0:
                    return torch.zeros([], device=logits.device)
                return focal(logits_flat, targets_flat)

        def val_criterion_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return masked_bce_with_logits(logits, targets, None)

    # Optional separate LR parameter groups for backbone vs head/prompt in train_backbone mode.
    bb_lr = float(getattr(cfg, "backbone_lr", 0.0) or 0.0)
    head_lr = float(getattr(cfg, "head_lr", 0.0) or 0.0)
    use_param_groups = cfg.train_backbone and (bb_lr > 0.0 or head_lr > 0.0)
    if use_param_groups:
        backbone_params = list(net.backbone.parameters())
        head_params = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": bb_lr if bb_lr > 0.0 else cfg.lr,
                                 "weight_decay": cfg.weight_decay})
        if head_params:
            param_groups.append({"params": head_params, "lr": head_lr if head_lr > 0.0 else cfg.lr,
                                 "weight_decay": cfg.weight_decay})
        optim = torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        optim = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    scheduler = None
    scheduler_step_each_batch = False
    min_factor = cfg.min_lr / cfg.lr if cfg.lr > 0 else 0.0
    min_factor = min(min_factor, 1.0)
    if cfg.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(cfg.epochs, 1))
    elif cfg.lr_scheduler == "cosine_wr":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optim, T_0=5, T_mult=2, eta_min=cfg.min_lr
        )
    elif cfg.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="min", factor=0.5, patience=2, min_lr=cfg.min_lr
        )
    elif cfg.lr_scheduler in {"cosine_warmup", "linear_warmup"}:
        scheduler_step_each_batch = True
        decay_steps = max(total_train_steps - warmup_steps, 1)

        def lr_lambda(current_step: int):
            if current_step < warmup_steps:
                return max(min_factor, float(current_step + 1) / float(max(1, warmup_steps)))
            progress = float(current_step - warmup_steps) / float(decay_steps)
            if cfg.lr_scheduler == "cosine_warmup":
                factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            else:
                factor = 1.0 - progress
            return max(min_factor, factor)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_lambda)

    if scheduler is not None and scheduler_step_each_batch:
        init_factor = scheduler.lr_lambdas[0](0) if getattr(scheduler, "lr_lambdas", None) else 1.0
        base_lrs = getattr(scheduler, "base_lrs", [cfg.lr for _ in optim.param_groups])
        for pg, base_lr in zip(optim.param_groups, base_lrs):
            pg["lr"] = base_lr * init_factor

    use_swa = getattr(cfg, "swa_start", 0) > 0
    if use_swa:
        from torch.optim.swa_utils import AveragedModel, SWALR
        swa_model = AveragedModel(net)
        swa_scheduler = SWALR(optim, swa_lr=cfg.swa_lr)

    use_amp = bool(cfg.amp and device.type == "cuda")
    amp_dtype = torch.float16 if cfg.amp_dtype == "fp16" else torch.bfloat16
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
    scaler_amp = (torch.cuda.amp.GradScaler(enabled=(use_amp and cfg.amp_dtype == "fp16")) if use_amp else None)

    os.makedirs(cfg.output_dir, exist_ok=True)
    log_csv = os.path.join(cfg.output_dir, "training_log.csv")
    if is_reg:
        m = str(getattr(cfg, "early_stop_metric", "rmse") or "rmse").lower()
        if m not in {"rmse", "mae", "mse", "r2", "pearson"}:
            cfg.early_stop_metric = "rmse"
    if is_reg:
        write_csv_header(log_csv, ["epoch", "lr", "train_loss", "val_rmse", "val_mae", "val_r2", "val_pearson", "val_attn_sp"])
    else:
        write_csv_header(log_csv, ["epoch", "lr", "train_loss", "val_acc", "val_f1", "val_bacc", "val_auc", "val_ap", "val_attn_sp"])

    dummy_X = np.zeros((len(y), 1, 1), dtype=np.float32)
    dummy_mask = length_mask

    if is_reg:
        metric = str(getattr(cfg, "early_stop_metric", "rmse") or "rmse").lower()
        minimize = metric in {"rmse", "mae", "mse"}
        best_init = float("inf") if minimize else -float("inf")
    else:
        best_init = -1.0
    best = {"score": best_init, "state": None, "epoch": 0}
    no_improve = 0
    try:
        val_every = int(getattr(cfg, "val_every", 1))
    except Exception:
        val_every = 1

    for ep in range(1, cfg.epochs + 1):
        if stage_backbone and backbone_frozen and ep > freeze_epochs:
            _unfreeze_backbone_after_warmup()
            msg = f"[train] unfreezing backbone at epoch {ep} (train_backbone on)."
            if HAVE_RICH and console is not None:
                console.log(msg)
            else:
                print(msg)

        net.train()
        if stage_backbone and backbone_frozen:
            net.backbone.model.eval()

        epoch_loss_sum, epoch_seen = 0.0, 0
        ema_loss, ema_gn, ema_acc = None, 0.0, None
        correct_cum, seen_cum = 0.0, 0.0

        if cfg.multitask_mode == "joint" and cfg.num_tasks > 1 and getattr(cfg, "balance_tasks", False):
            base_iter = _balanced_batches_indices_by_task_multi(
                y, cfg.batch_size, steps=steps_per_epoch, seed=cfg.seed
            )
        else:
            base_iter = batches_token(
                dummy_X, dummy_mask, y, cfg.batch_size, shuffle=True,
                balanced=(cfg.balanced_batch and groups is None and (not is_reg)),
                uniform_groups=groups,
                uniform_strict=getattr(cfg, "uniform_strict", True),
                steps_per_epoch=steps_per_epoch,
                yield_indices=True
            )

        batch_indices_list = list(base_iter)
        steps_this_epoch = len(batch_indices_list)
        pos_iter = range(steps_this_epoch)
        iterator = pos_iter
        if cfg.use_tqdm and HAVE_TQDM and tqdm is not None:
            iterator = tqdm(pos_iter, total=steps_this_epoch, leave=False, desc=f"Epoch {ep}/{cfg.epochs}")

        use_prefetch = bool(getattr(cfg, "token_prefetch", True)) and hasattr(net.backbone, "prefill_token_cache")
        prefetch_pool = ThreadPoolExecutor(max_workers=1) if use_prefetch else None
        prefetch_future = None

        for step, pos in enumerate(iterator, 1):
            batch_idx = batch_indices_list[pos]
            if len(batch_idx) == 0:
                continue
            if prefetch_future is not None:
                try:
                    prefetch_future.result()
                except Exception:
                    pass
                prefetch_future = None
            if prefetch_pool is not None and (pos + 1) < steps_this_epoch:
                next_idx = batch_indices_list[pos + 1]
                if len(next_idx) > 0:
                    next_seqs = [train_seqs[i] for i in next_idx]
                    prefetch_future = prefetch_pool.submit(net.backbone.prefill_token_cache, next_seqs)
            seq_batch_raw = [train_seqs[i] for i in batch_idx]
            seq_batch = augment_batch(seq_batch_raw, cfg, rng)
            idx_tensor = torch.as_tensor(batch_idx, device=device, dtype=torch.long)
            yb = y_tensor.index_select(0, idx_tensor)

            optim.zero_grad(set_to_none=True)

            with autocast_ctx:
                if cfg.r_drop_alpha > 0.0:
                    logits1, attn1 = net(seq_batch)
                    logits2, attn2 = net(seq_batch)
                    logits1 = torch.nan_to_num(logits1, nan=0.0, posinf=logit_clip, neginf=-logit_clip).clamp_(-logit_clip, logit_clip)
                    logits2 = torch.nan_to_num(logits2, nan=0.0, posinf=logit_clip, neginf=-logit_clip).clamp_(-logit_clip, logit_clip)
                    cls_loss = (criterion_fn(logits1, yb) + criterion_fn(logits2, yb)) * 0.5
                    if is_reg:
                        cons = F.mse_loss(logits1, logits2, reduction="mean")
                        loss = cls_loss + cfg.r_drop_alpha * cons
                    else:
                        p1 = torch.sigmoid(logits1)
                        p2 = torch.sigmoid(logits2)
                        q1 = torch.stack([p1, 1 - p1], dim=-1).clamp(1e-8, 1 - 1e-8)
                        q2 = torch.stack([p2, 1 - p2], dim=-1).clamp(1e-8, 1 - 1e-8)
                        kl = F.kl_div(q1.log(), q2, reduction="batchmean") + F.kl_div(q2.log(), q1, reduction="batchmean")
                        loss = cls_loss + cfg.r_drop_alpha * kl
                    logits = (logits1 + logits2) * 0.5
                    attn = (attn1 + attn2) * 0.5
                else:
                    logits, attn = net(seq_batch)
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=logit_clip, neginf=-logit_clip).clamp_(-logit_clip, logit_clip)

                    if cfg.mixup_alpha > 0.0:
                        lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
                        perm = torch.randperm(yb.size(0), device=device)
                        yb_perm = yb[perm]
                        yb_mix = lam * yb + (1.0 - lam) * yb_perm
                        cls_loss = criterion_fn(logits, yb_mix)
                    else:
                        cls_loss = criterion_fn(logits, yb)

                    loss = cls_loss

                if cfg.attn_entropy_lambda > 0.0 and cfg.pool_type in ("attn", "prompt"):
                    attn_for_ent = attn.mean(dim=1) if attn.dim() == 3 else attn
                    attn_safe = attn_for_ent.clamp(min=1e-9)
                    entropy = -(attn_safe * attn_safe.log()).sum(dim=1).mean()
                    loss = loss + cfg.attn_entropy_lambda * entropy

                if (cfg.attn_sparse_lambda > 0.0 or cfg.attn_smooth_lambda > 0.0) and cfg.pool_type in ("attn", "prompt"):
                    attn_reg = attn.mean(dim=1) if attn.dim() == 3 else attn
                    if cfg.attn_sparse_lambda > 0.0:
                        a_safe = attn_reg.clamp(min=1e-9)
                        entropy = -(a_safe * a_safe.log()).sum(dim=-1).mean()
                        loss = loss + cfg.attn_sparse_lambda * (-entropy)
                    if cfg.attn_smooth_lambda > 0.0 and attn_reg.size(-1) > 1:
                        diff = attn_reg[:, 1:] - attn_reg[:, :-1]
                        loss = loss + cfg.attn_smooth_lambda * (diff ** 2).mean()

                if cfg.pool_type == "prompt" and getattr(cfg, "prompt_ortho_lambda", 0.0) > 0.0:
                    loss = loss + cfg.prompt_ortho_lambda * net.prompt_ortho_loss()

            if not torch.isfinite(loss):
                if cfg.use_tqdm and HAVE_TQDM and tqdm is not None:
                    iterator.write("[warn] non-finite loss → skip batch")
                continue

            if scaler_amp is not None:
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optim)
                sanitize_grads(net, max_val=1e4)
                grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                if not math.isfinite(float(grad_norm)):
                    optim.zero_grad(set_to_none=True)
                    if cfg.use_tqdm and HAVE_TQDM and tqdm is not None:
                        iterator.write("[warn] non-finite grad norm → skip step")
                    continue
                scaler_amp.step(optim)
                scaler_amp.update()
                sanitize_params(net, max_val=1e6)
            else:
                loss.backward()
                sanitize_grads(net, max_val=1e4)
                grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                if not math.isfinite(float(grad_norm)):
                    optim.zero_grad(set_to_none=True)
                    if cfg.use_tqdm and HAVE_TQDM and tqdm is not None:
                        iterator.write("[warn] non-finite grad norm → skip step")
                    continue
                optim.step()
                sanitize_params(net, max_val=1e6)

            if scheduler is not None and scheduler_step_each_batch and not (use_swa and ep >= cfg.swa_start):
                scheduler.step()

            bs = len(seq_batch)
            lv = float(loss.detach().cpu())
            epoch_loss_sum += lv * bs
            epoch_seen += bs

            with torch.no_grad():
                pred_logits = logits
                if is_reg:
                    if pred_logits.ndim == 1 and yb.ndim > 1:
                        pred_logits = pred_logits.unsqueeze(-1)
                    mask_valid = torch.isfinite(yb)
                    if mask_valid.any():
                        err = (pred_logits[mask_valid] - yb[mask_valid]).float()
                        err2 = (err ** 2)
                        batch_mse = float(err2.mean().detach().cpu())
                        batch_rmse = math.sqrt(batch_mse) if batch_mse >= 0 else float("nan")
                        correct = float(err2.sum().detach().cpu())
                        total = float(mask_valid.float().sum().detach().cpu())
                    else:
                        batch_rmse = 0.0
                        correct = 0.0
                        total = 0.0
                    ema_acc = batch_rmse if ema_acc is None else (0.9 * ema_acc + 0.1 * batch_rmse)
                    correct_cum += correct
                    seen_cum += total
                    run_acc = math.sqrt(correct_cum / max(seen_cum, 1e-6)) if seen_cum > 0 else 0.0
                else:
                    if yb.ndim == 1:
                        preds = (pred_logits >= 0).float()
                        correct = (preds == yb).float().sum().item()
                        total = float(yb.numel())
                    else:
                        if pred_logits.ndim == 1:
                            pred_logits = pred_logits.unsqueeze(-1)
                        mask_valid = (yb >= 0)
                        if mask_valid.any():
                            preds = (pred_logits >= 0).float()
                            correct = ((preds == yb) & mask_valid).float().sum().item()
                            total = mask_valid.float().sum().item()
                        else:
                            correct = 0.0
                            total = 0.0
                    batch_acc = correct / max(total, 1e-6) if total > 0 else 0.0
                    ema_acc = batch_acc if ema_acc is None else (0.9 * ema_acc + 0.1 * batch_acc)
                    correct_cum += correct
                    seen_cum += total
                    run_acc = correct_cum / max(seen_cum, 1e-6)

            ema_loss = lv if ema_loss is None else (0.9 * ema_loss + 0.1 * lv)
            ema_gn = 0.9 * ema_gn + 0.1 * float(grad_norm)

            if cfg.use_tqdm and HAVE_TQDM and tqdm is not None and (
                cfg.tqdm_update_every <= 1 or step % cfg.tqdm_update_every == 0 or step == steps_this_epoch
            ):
                if is_reg:
                    iterator.set_postfix({
                        "loss(ema)": f"{ema_loss:.4f}",
                        "rmse(ema)": f"{ema_acc:.4f}",
                        "rmse(run)": f"{run_acc:.4f}",
                        "gnorm": f"{ema_gn:.2f}",
                        "lr": f"{optim.param_groups[0]['lr']:.2e}",
                    })
                else:
                    iterator.set_postfix({
                        "loss(ema)": f"{ema_loss:.4f}",
                        "acc(ema)": f"{ema_acc:.4f}",
                        "acc(run)": f"{run_acc:.4f}",
                        "gnorm": f"{ema_gn:.2f}",
                        "lr": f"{optim.param_groups[0]['lr']:.2e}",
                    })

        if prefetch_future is not None:
            try:
                prefetch_future.result()
            except Exception:
                pass
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=False)

        train_loss = epoch_loss_sum / max(1, epoch_seen)

        save_attn_path = getattr(cfg, "save_val_attn", "") or ""
        save_attn_idx = int(getattr(cfg, "save_val_attn_idx", 0) or 0)
        attn_example = None
        seq_example = None
        save_attn_dir = getattr(cfg, "save_val_attn_dir", "") or ""
        save_attn_count = max(0, int(getattr(cfg, "save_val_attn_count", 0) or 0))
        attn_examples = []
        mask_example = None
        mask_examples = []
        tokens_example = None
        tokens_examples = []

        do_val_epoch = bool(val_every > 0 and (ep % val_every == 0 or ep == cfg.epochs))

        val_loss = float("nan")
        val_acc = val_f1 = val_bacc = val_auc = val_ap = float("nan")
        val_rmse = val_mae = val_r2 = val_pearson = float("nan")
        val_attn_sparsity = float("nan")
        per_task_metrics: Optional[List[Dict[str, Any]]] = None

        if do_val_epoch:
            net.eval()
            with torch.no_grad():
                all_logits = []
                val_loss_sum = 0.0
                val_seen = 0
                val_attn_sparsity_sum = 0.0
                val_attn_sparsity_count = 0

                for i in range(0, len(val_seqs), cfg.batch_size):
                    seq_batch = val_seqs[i:i + cfg.batch_size]
                    yb = y_val_tensor[i:i + len(seq_batch)]
                    logits, attn = net(seq_batch)
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=logit_clip, neginf=-logit_clip).clamp_(-logit_clip, logit_clip)
                    loss_val = val_criterion_fn(logits, yb)
                    val_loss_sum += float(loss_val.detach().cpu()) * len(seq_batch)
                    val_seen += len(seq_batch)
                    all_logits.append(logits.detach().cpu())
                    attn_mask_batch = getattr(net.backbone, "_last_attn_mask", None)
                    tokens_batch = getattr(net.backbone, "_last_tokens", None)

                    if cfg.pool_type in ("attn", "prompt"):
                        sparsity_batch = attn_sparsity_from_entropy(attn.detach())
                        val_attn_sparsity_sum += sparsity_batch * len(seq_batch)
                        val_attn_sparsity_count += len(seq_batch)

                    # Capture one validation sample attention map for visualization.
                    global_start = i
                    global_end = i + len(seq_batch)
                    if save_attn_path and attn_example is None:
                        if save_attn_idx >= global_start and save_attn_idx < global_end:
                            local_idx = save_attn_idx - global_start
                            attn_example = attn[local_idx].detach().cpu()
                            seq_example = seq_batch[local_idx]
                            if attn_mask_batch is not None:
                                mask_example = attn_mask_batch[local_idx].detach().cpu()
                            if tokens_batch is not None:
                                tokens_example = tokens_batch[local_idx]
                    if save_attn_dir and len(attn_examples) < save_attn_count:
                        for local_idx in range(len(seq_batch)):
                            global_idx = global_start + local_idx
                            if len(attn_examples) >= save_attn_count:
                                break
                            attn_examples.append((global_idx, attn[local_idx].detach().cpu(), seq_batch[local_idx]))
                            if attn_mask_batch is not None:
                                mask_examples.append(attn_mask_batch[local_idx].detach().cpu())
                            if tokens_batch is not None:
                                tokens_examples.append(tokens_batch[local_idx])

                logits_val = torch.cat(all_logits, dim=0)
                val_loss = val_loss_sum / max(1, val_seen)

                if cfg.pool_type in ("attn", "prompt") and val_attn_sparsity_count > 0:
                    val_attn_sparsity = val_attn_sparsity_sum / val_attn_sparsity_count
                else:
                    val_attn_sparsity = float("nan")

                y_val_np = y_val
                if y_val_np.ndim == 1:
                    y_val_np = y_val_np[:, None]

                if is_reg:
                    preds = logits_val.numpy()
                    if preds.ndim == 1:
                        preds = preds[:, None]
                    if y_val_np.shape[1] != preds.shape[1] and preds.shape[1] == 1:
                        preds = np.broadcast_to(preds, (preds.shape[0], y_val_np.shape[1]))

                    def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
                        if y_true.size < 2:
                            return float("nan")
                        ss_res = float(np.sum((y_true - y_pred) ** 2))
                        ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
                        if not (np.isfinite(ss_tot) and ss_tot > 0):
                            return float("nan")
                        return float(1.0 - ss_res / ss_tot)

                    def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
                        if y_true.size < 2:
                            return float("nan")
                        yt = y_true.astype(float)
                        yp = y_pred.astype(float)
                        if float(np.std(yt)) <= 0 or float(np.std(yp)) <= 0:
                            return float("nan")
                        c = np.corrcoef(yt, yp)
                        return float(c[0, 1])

                    mask = np.isfinite(y_val_np)
                    if not np.any(mask):
                        val_rmse = val_mae = val_r2 = val_pearson = float("nan")
                    else:
                        y_true_flat = y_val_np[mask].astype(np.float32)
                        y_pred_flat = preds[mask].astype(np.float32)
                        err = (y_pred_flat - y_true_flat).astype(np.float64)
                        mse = float(np.mean(err**2))
                        val_rmse = float(np.sqrt(mse))
                        val_mae = float(np.mean(np.abs(err)))
                        val_r2 = _safe_r2(y_true_flat, y_pred_flat)
                        val_pearson = _safe_pearson(y_true_flat, y_pred_flat)

                    if y_val_np.shape[1] > 1:
                        T = y_val_np.shape[1]
                        names = cfg.task_names if hasattr(cfg, "task_names") else [f"task{i}" for i in range(T)]
                        if len(names) < T:
                            names = list(names) + [f"task{i}" for i in range(len(names), T)]
                        names = names[:T]

                        per_task_metrics = []
                        for t in range(T):
                            mt = np.isfinite(y_val_np[:, t])
                            if not np.any(mt):
                                m_t = {"task": names[t], "n": 0, "rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "pearson": float("nan")}
                            else:
                                yt = y_val_np[mt, t].astype(np.float32)
                                yp = preds[mt, t].astype(np.float32)
                                err = (yp - yt).astype(np.float64)
                                mse_t = float(np.mean(err**2))
                                m_t = {
                                    "task": names[t],
                                    "n": int(yt.shape[0]),
                                    "rmse": float(np.sqrt(mse_t)),
                                    "mae": float(np.mean(np.abs(err))),
                                    "r2": _safe_r2(yt, yp),
                                    "pearson": _safe_pearson(yt, yp),
                                }
                            per_task_metrics.append(m_t)
                else:
                    p = torch.sigmoid(logits_val).numpy()
                    if p.ndim == 1:
                        p = p[:, None]
                    mask = y_val_np >= 0
                    if not np.any(mask):
                        val_acc = val_f1 = val_bacc = val_auc = val_ap = float("nan")
                    else:
                        y_true_flat = y_val_np[mask].astype(int)
                        p_flat = p[mask]
                        pred_flat = (p_flat >= 0.5).astype(int)
                        from sklearn.metrics import (
                            accuracy_score,
                            f1_score,
                            balanced_accuracy_score,
                            roc_auc_score,
                            average_precision_score,
                        )

                        val_acc = accuracy_score(y_true_flat, pred_flat)
                        val_f1 = f1_score(y_true_flat, pred_flat)
                        val_bacc = balanced_accuracy_score(y_true_flat, pred_flat)
                        try:
                            val_auc = roc_auc_score(y_true_flat, p_flat)
                        except Exception:
                            val_auc = float("nan")
                        try:
                            val_ap = average_precision_score(y_true_flat, p_flat)
                        except Exception:
                            val_ap = float("nan")

                    if y_val_np.shape[1] > 1:
                        T = y_val_np.shape[1]
                        names = cfg.task_names if hasattr(cfg, "task_names") else [f"task{i}" for i in range(T)]
                        if len(names) < T:
                            names = list(names) + [f"task{i}" for i in range(len(names), T)]
                        names = names[:T]

                        per_task_metrics = []
                        from sklearn.metrics import (
                            accuracy_score,
                            f1_score,
                            balanced_accuracy_score,
                            roc_auc_score,
                            average_precision_score,
                        )

                        for t in range(T):
                            mt = y_val_np[:, t] >= 0
                            if not np.any(mt):
                                m_t = {
                                    "task": names[t],
                                    "n": 0,
                                    "accuracy": float("nan"),
                                    "f1": float("nan"),
                                    "balanced_accuracy": float("nan"),
                                    "roc_auc": float("nan"),
                                    "ap": float("nan"),
                                }
                            else:
                                y_t = y_val_np[mt, t].astype(int)
                                p_t = p[mt, t]
                                pred_t = (p_t >= 0.5).astype(int)
                                acc_t = accuracy_score(y_t, pred_t)
                                f1_t = f1_score(y_t, pred_t)
                                bacc_t = balanced_accuracy_score(y_t, pred_t)
                                try:
                                    auc_t = roc_auc_score(y_t, p_t)
                                except Exception:
                                    auc_t = float("nan")
                                try:
                                    ap_t = average_precision_score(y_t, p_t)
                                except Exception:
                                    ap_t = float("nan")
                                m_t = {
                                    "task": names[t],
                                    "n": int(y_t.shape[0]),
                                    "accuracy": float(acc_t),
                                    "f1": float(f1_t),
                                    "balanced_accuracy": float(bacc_t),
                                    "roc_auc": float(auc_t),
                                    "ap": float(ap_t),
                                }
                            per_task_metrics.append(m_t)

            def _save_heatmap(attn_mat_np, labels, path):
                fig = plt.figure(figsize=(max(6, len(labels) / 10), 2.5))
                plt.imshow(attn_mat_np, aspect="auto", cmap="viridis")
                plt.yticks([])
                plt.xticks(range(len(labels)), labels, rotation=90, fontsize=6)
                plt.colorbar(label="attention")
                plt.tight_layout()
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                plt.savefig(path, dpi=200)
                plt.close(fig)

            if save_attn_path:
                if attn_example is not None and HAVE_MPL and plt is not None:
                    attn_mat = attn_example
                    if attn_mat.ndim == 1:
                        attn_mat = attn_mat[None, :]
                    attn_mat_np = attn_mat.numpy()
                    L = attn_mat_np.shape[-1]
                    labels = tokens_example if tokens_example is not None else list(seq_example)
                    if mask_example is not None:
                        mask_np = mask_example.numpy()
                        valid_len = int(mask_np[:L].sum())
                        L = min(L, valid_len)
                    attn_mat_np = attn_mat_np[:, :L]
                    labels = labels[:L]

                    _save_heatmap(attn_mat_np, labels, save_attn_path)
                    if HAVE_RICH and console is not None:
                        console.log(f"[viz] val attention heatmap -> {save_attn_path}")
                    else:
                        print(f"[viz] val attention heatmap -> {save_attn_path}")
                elif attn_example is None:
                    if HAVE_RICH and console is not None:
                        console.log("[viz] skip attention heatmap: index out of range or empty attn.")
                    else:
                        print("[viz] skip attention heatmap: index out of range or empty attn.")
                else:
                    if HAVE_RICH and console is not None:
                        console.log("[viz] matplotlib not available; skip attention heatmap.")
                    else:
                        print("[viz] matplotlib not available; skip attention heatmap.")

            if save_attn_dir and save_attn_count > 0:
                if HAVE_MPL and plt is not None and attn_examples:
                    os.makedirs(save_attn_dir, exist_ok=True)
                    saved_paths = []
                    for idx_in_list, (global_idx, attn_item, seq_item) in enumerate(attn_examples):
                        attn_mat = attn_item
                        if attn_mat.ndim == 1:
                            attn_mat = attn_mat[None, :]
                        attn_mat_np = attn_mat.numpy()
                        L = attn_mat_np.shape[-1]
                        labels = tokens_examples[idx_in_list] if (tokens_examples and idx_in_list < len(tokens_examples)) else list(seq_item)
                        if mask_examples and idx_in_list < len(mask_examples):
                            mask_np = mask_examples[idx_in_list].numpy()
                            valid_len = int(mask_np[:L].sum())
                            L = min(L, valid_len)
                        attn_mat_np = attn_mat_np[:, :L]
                        labels = labels[:L]

                        path = os.path.join(save_attn_dir, f"attn_{global_idx}.png")
                        _save_heatmap(attn_mat_np, labels, path)
                        saved_paths.append(path)
                    msg = f"[viz] val attention heatmaps -> {', '.join(saved_paths)}"
                    if HAVE_RICH and console is not None:
                        console.log(msg)
                    else:
                        print(msg)
                elif not attn_examples:
                    if HAVE_RICH and console is not None:
                        console.log("[viz] skip multi attention heatmaps: not enough samples or empty attn.")
                    else:
                        print("[viz] skip multi attention heatmaps: not enough samples or empty attn.")
                else:
                    if HAVE_RICH and console is not None:
                        console.log("[viz] matplotlib not available; skip multi attention heatmaps.")
                    else:
                        print("[viz] matplotlib not available; skip multi attention heatmaps.")

        cur_lr = optim.param_groups[0]["lr"]

        if scheduler is not None and not scheduler_step_each_batch and not (use_swa and ep >= cfg.swa_start):
            if cfg.lr_scheduler == "plateau":
                if do_val_epoch:
                    scheduler.step(val_loss)
                elif val_every <= 0:
                    scheduler.step(train_loss)
            else:
                scheduler.step()

        if use_swa and ep >= cfg.swa_start:
            swa_model.update_parameters(net)
            swa_scheduler.step()

        if is_reg:
            val_metrics = {
                "rmse": val_rmse,
                "mae": val_mae,
                "r2": val_r2,
                "pearson": val_pearson,
                "attn_sparsity": val_attn_sparsity,
            }
        else:
            val_metrics = {
                "accuracy": val_acc,
                "f1": val_f1,
                "balanced_accuracy": val_bacc,
                "roc_auc": val_auc,
                "ap": val_ap,
                "attn_sparsity": val_attn_sparsity,
            }
        if per_task_metrics is not None:
            val_metrics["per_task"] = per_task_metrics

        epoch_summary_table(ep, cur_lr, train_loss, val_metrics)

        if per_task_metrics is not None:
            if HAVE_RICH and console is not None:
                from rich.table import Table
                if is_reg:
                    ttable = Table(title=f"Epoch {ep} Per-task Validation (Regression)", show_header=True)
                    for col in ["Task", "N", "RMSE", "MAE", "R2", "Pearson"]:
                        ttable.add_column(col, justify="right")
                    for m_t in per_task_metrics:
                        ttable.add_row(
                            m_t["task"],
                            str(m_t["n"]),
                            f"{m_t.get('rmse', float('nan')):.6f}",
                            f"{m_t.get('mae', float('nan')):.6f}",
                            f"{m_t.get('r2', float('nan')):.6f}",
                            f"{m_t.get('pearson', float('nan')):.6f}",
                        )
                else:
                    ttable = Table(title=f"Epoch {ep} Per-task Validation", show_header=True)
                    for col in ["Task", "N", "Acc", "F1", "BAcc", "AUC", "AP"]:
                        ttable.add_column(col, justify="right")
                    for m_t in per_task_metrics:
                        ttable.add_row(
                            m_t["task"],
                            str(m_t["n"]),
                            f"{m_t['accuracy']:.4f}",
                            f"{m_t['f1']:.4f}",
                            f"{m_t['balanced_accuracy']:.4f}",
                            f"{m_t['roc_auc']:.4f}",
                            f"{m_t['ap']:.4f}",
                        )
                console.print(ttable)
            else:
                print("Per-task validation:")
                for m_t in per_task_metrics:
                    if is_reg:
                        print(
                            f"  [{m_t['task']}] n={m_t['n']} "
                            f"rmse={m_t.get('rmse', float('nan')):.6f} mae={m_t.get('mae', float('nan')):.6f} "
                            f"r2={m_t.get('r2', float('nan')):.6f} pearson={m_t.get('pearson', float('nan')):.6f}"
                        )
                    else:
                        print(
                            f"  [{m_t['task']}] n={m_t['n']} "
                            f"acc={m_t['accuracy']:.4f} f1={m_t['f1']:.4f} "
                            f"bacc={m_t['balanced_accuracy']:.4f} auc={m_t['roc_auc']:.4f} "
                            f"ap={m_t['ap']:.4f}"
                        )

        if is_reg:
            write_csv_row(log_csv, [ep, cur_lr, train_loss, val_rmse, val_mae, val_r2, val_pearson, val_attn_sparsity])
        else:
            write_csv_row(log_csv, [ep, cur_lr, train_loss, val_acc, val_f1, val_bacc, val_auc, val_ap, val_attn_sparsity])

        if do_val_epoch:
            if is_reg:
                metric_name = str(getattr(cfg, "early_stop_metric", "rmse") or "rmse").lower()
                if metric_name not in {"rmse", "mae", "mse", "r2", "pearson"}:
                    metric_name = "rmse"
                    cfg.early_stop_metric = "rmse"
                early_metric = {
                    "rmse": val_rmse,
                    "mae": val_mae,
                    "mse": float(val_rmse) ** 2 if np.isfinite(val_rmse) else float("nan"),
                    "r2": val_r2,
                    "pearson": val_pearson,
                }.get(metric_name, val_rmse)
                minimize = metric_name in {"rmse", "mae", "mse"}
                improved = (early_metric < best["score"]) if minimize else (early_metric > best["score"])
            else:
                early_metric = {
                    "accuracy": val_acc,
                    "f1": val_f1,
                    "balanced_accuracy": val_bacc,
                }.get(cfg.early_stop_metric, val_bacc)
                improved = early_metric > best["score"]

            if improved:
                best["score"] = early_metric
                best["state"] = {
                    "model": (swa_model.module.state_dict() if (use_swa and ep >= cfg.swa_start) else net.state_dict()),
                    "cfg": cfg.__dict__,
                }
                best["epoch"] = ep
                no_improve = 0
                ckpt_path = persist_best_checkpoint(
                    cfg.output_dir, best["state"]["model"], ep, cfg.early_stop_metric, float(early_metric)
                )
                if HAVE_RICH and console is not None:
                    console.log(f"[green]New best[/green] {cfg.early_stop_metric}={early_metric:.4f} -> {ckpt_path}")
                else:
                    print(f"[best] epoch={ep} {cfg.early_stop_metric}={early_metric:.4f} -> {ckpt_path}")
            else:
                no_improve += 1

            if cfg.early_stop_patience > 0 and no_improve >= cfg.early_stop_patience:
                if HAVE_RICH and console is not None:
                    console.log(f"[yellow]Early stopping[/yellow] at epoch {ep}.")
                break

    if use_swa and best["state"] is not None:
        net.load_state_dict(best["state"]["model"])
        if HAVE_RICH and console is not None:
            console.print(f"[cyan]SWA model loaded (best at epoch {best['epoch']}).[/cyan]")

    if best["state"] is not None:
        net.load_state_dict(best["state"]["model"])
        if HAVE_RICH and console is not None:
            console.print(f"[green]Best model at epoch {best['epoch']} ({cfg.early_stop_metric}={best['score']:.4f}).[/]")

    torch.save(net.state_dict(), os.path.join(cfg.output_dir, "gqp_model.pt"))
    with open(os.path.join(cfg.output_dir, "train_cfg.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=2)
    if HAVE_RICH and console is not None:
        console.print(f"[cyan]Saved model to {cfg.output_dir}[/cyan]")
    return net


__all__ = ["train_attn_mlp"]
