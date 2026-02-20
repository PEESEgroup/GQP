import argparse
import csv
import json
import math
import os
from typing import Iterable

import torch

from .config import TrainConfig, resolve_device
from .data import (
    load_jsonl_sequences,
    load_jsonl_multitask,
    load_jsonl_regression,
    load_jsonl_multitask_regression,
    prepare_from_npz,
)
from .evaluation import (
    evaluate_attn_mlp,
    evaluate_attn_mlp_regression,
    fit_temperature_and_threshold,
    plot_feature_importance,
)
from .io import load_checkpoint
from .training import train_attn_mlp
import numpy as np


def _subset_train_data(train_seqs, labels, pct: float):
    pct = float(pct)
    if pct >= 100.0:
        return train_seqs, labels
    if pct <= 0.0:
        raise ValueError("train_subset_pct must be > 0")
    total = len(train_seqs)
    keep = max(1, int(math.ceil(total * pct / 100.0)))
    if keep >= total:
        return train_seqs, labels
    print(f"[train] subset: using first {keep}/{total} samples ({pct:.2f}%) of training set (order preserved)")
    return train_seqs[:keep], labels[:keep]


def _report_label_stats(
    labels: np.ndarray,
    task_names: Iterable[str] = None,
    prefix: str = "train",
    task_type: str = "classification",
):
    arr = np.asarray(labels)
    is_reg = str(task_type or "classification").lower() == "regression" or np.issubdtype(arr.dtype, np.floating)

    if arr.ndim == 1:
        if is_reg:
            m = np.isfinite(arr)
            if not np.any(m):
                print(f"[{prefix}] labels: n=0 (all NaN)")
                return
            v = arr[m].astype(np.float64)
            print(
                f"[{prefix}] labels: n={int(v.size)} mean={float(v.mean()):.6f} std={float(v.std()):.6f} "
                f"min={float(v.min()):.6f} max={float(v.max()):.6f}"
            )
        else:
            pos = int((arr == 1).sum())
            neg = int((arr == 0).sum())
            total = max(1, pos + neg)
            pos_pct = pos / total * 100.0
            print(f"[{prefix}] labels: pos={pos} neg={neg} pos%={pos_pct:.2f}")
        return

    names = list(task_names) if task_names is not None else [f"task{i}" for i in range(arr.shape[1])]
    if len(names) < arr.shape[1]:
        names = names + [f"task{i}" for i in range(len(names), arr.shape[1])]
    names = names[:arr.shape[1]]

    for t, name in enumerate(names):
        if is_reg:
            mask = np.isfinite(arr[:, t])
            unlabeled = int((~mask).sum())
            if not np.any(mask):
                print(f"[{prefix}] {name}: n=0 (all NaN) unlabeled={unlabeled}")
                continue
            v = arr[mask, t].astype(np.float64)
            extra = f" unlabeled={unlabeled}" if unlabeled > 0 else ""
            print(
                f"[{prefix}] {name}: n={int(v.size)} mean={float(v.mean()):.6f} std={float(v.std()):.6f} "
                f"min={float(v.min()):.6f} max={float(v.max()):.6f}{extra}"
            )
        else:
            mask = arr[:, t] >= 0
            pos = int((arr[mask, t] == 1).sum())
            neg = int((arr[mask, t] == 0).sum())
            unlabeled = int((~mask).sum())
            total = max(1, pos + neg)
            pos_pct = pos / total * 100.0
            extra = f" unlabeled={unlabeled}" if unlabeled > 0 else ""
            print(f"[{prefix}] {name}: pos={pos} neg={neg}{extra} pos%={pos_pct:.2f}")


def build_argparser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    # prepare
    pp = sub.add_parser("prepare", help="Convert NPZ to JSONL")
    pp.add_argument("--data_root", type=str, required=True)
    pp.add_argument("--task", type=str, required=True)
    pp.add_argument("--out_dir", type=str, required=True)

    # train
    tp = sub.add_parser("train", help="Train end-to-end ESM model (classification/regression) with input-level learnable CLS token")
    tp.add_argument("--train_json", type=str, required=True)
    tp.add_argument("--val_json", type=str, required=True)
    tp.add_argument("--out_dir", type=str, required=True)

    tp.add_argument("--cls_hidden", type=int, default=128)
    tp.add_argument("--cls_dropout", type=float, default=0.0)
    tp.add_argument("--cls_layers", type=int, default=2)

    tp.add_argument("--attn_temperature", type=float, default=0.3)
    tp.add_argument("--attn_topk", type=int, default=0)
    tp.add_argument("--attn_entropy_lambda", type=float, default=0.0)

    tp.add_argument("--attn_heads", type=int, default=1)
    tp.add_argument("--attn_activation", type=str, default="softmax",
                    choices=["softmax", "sparsemax", "entmax15"])
    tp.add_argument("--gated", action="store_true", default=False)
    tp.add_argument("--gate_stopgrad", action="store_true", default=False,
                    help="Enable gated forward but stop gate branch from affecting backward gradients.")
    tp.add_argument("--attn_learn_temp", action="store_true", default=False)
    tp.add_argument("--pool_concat", action="store_true", default=False)

    tp.add_argument("--pool_type", type=str, default="attn",
                    choices=["attn", "avg", "max", "cls", "prompt"],
                    help="attn=token attention; prompt=multi-prompt cross-attention pooling")

    tp.add_argument("--prompt_tokens", type=int, default=1, help="Number of prompts (used when pool_type=prompt)")

    tp.add_argument("--epochs", type=int, default=30)
    tp.add_argument("--batch_size", type=int, default=16)
    tp.add_argument("--lr", type=float, default=2e-5)
    tp.add_argument("--backbone_lr", type=float, default=0.0,
                    help="Backbone LR used in train_backbone mode (>0 enables separate parameter group).")
    tp.add_argument("--head_lr", type=float, default=0.0,
                    help="Head/prompt LR used in train_backbone mode (>0 enables separate parameter group).")
    tp.add_argument("--weight_decay", type=float, default=5e-5)
    tp.add_argument("--seed", type=int, default=42)
    tp.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    tp.add_argument("--lr_scheduler", type=str, default="cosine_warmup",
                    choices=["none", "cosine", "plateau", "cosine_wr", "cosine_warmup", "linear_warmup"])
    tp.add_argument("--warmup_ratio", type=float, default=0.1,
                    help="Warmup ratio as a fraction of total steps (default: 10%).")
    tp.add_argument("--warmup_steps", type=int, default=0,
                    help="Explicit warmup steps (>0 overrides warmup_ratio).")
    tp.add_argument("--max_grad_norm", type=float, default=1.0)
    tp.add_argument("--min_lr", type=float, default=1e-6)
    tp.add_argument("--early_stop_patience", type=int, default=30)
    tp.add_argument("--early_stop_metric", type=str, default="accuracy",
                    choices=["accuracy", "f1", "balanced_accuracy", "rmse", "mae", "r2", "pearson"])
    tp.add_argument("--task_type", type=str, default="classification", choices=["classification", "regression"])
    tp.add_argument(
        "--val_every",
        type=int,
        default=1,
        help="Run validation every N epochs; 0 disables in-training validation and only runs eval at the end.",
    )
    tp.add_argument("--amp", action="store_true", default=False)
    tp.add_argument("--amp_dtype", type=str, default="bf16", choices=["fp16", "bf16"])
    tp.add_argument("--tqdm_update_every", type=int, default=1)
    tp.add_argument("--token_prefetch", action="store_true", default=True,
                    help="Enable one-batch-ahead tokenizer prefetch to overlap CPU tokenization with GPU compute.")
    tp.add_argument("--no_token_prefetch", action="store_false", dest="token_prefetch",
                    help="Disable tokenizer prefetch.")

    tp.add_argument("--loss", type=str, default="bce", choices=["bce", "focal", "cb_focal", "mse", "mae", "huber"])
    tp.add_argument("--focal_gamma", type=float, default=2.0)
    tp.add_argument("--alpha_pos", type=float, default=0.5)
    tp.add_argument("--cb_beta", type=float, default=0.9999)
    tp.add_argument("--balanced_batch", action="store_true", default=False)

    tp.add_argument("--uniform_sample_by", type=str, default="none",
                    choices=["none", "label", "length", "label_x_length"])
    tp.add_argument("--uniform_bins", type=int, default=5)
    tp.add_argument("--uniform_strict", action="store_true", default=False)
    tp.add_argument("--steps_per_epoch", type=int, default=0)

    tp.add_argument("--r_drop_alpha", type=float, default=0.0)
    tp.add_argument("--swa_start", type=int, default=0)
    tp.add_argument("--swa_lr", type=float, default=1e-3)

    tp.add_argument("--esm_backend", type=str, default="hf", choices=["hf"])
    tp.add_argument("--esm_model", type=str, default="facebook/esm2_t33_650M_UR50D")
    tp.add_argument("--esm_arch", type=str, default="auto",
                    choices=["auto", "esm2", "bert", "roberta", "protbert", "prott5", "llm2vec"])
    tp.add_argument("--esm_cache_dir", type=str, default="cache/gqp_tokens")
    tp.add_argument("--esm_embed_batch_size", type=int, default=4)
    tp.add_argument("--esm_fp16", action="store_true", default=False)
    tp.add_argument("--esm_max_len", type=int, default=512)
    tp.add_argument("--esm_use_input_embedding_only", action="store_true", default=False)

    tp.add_argument("--train_backbone", action="store_true", default=False)
    tp.add_argument("--backbone_freeze_epochs", type=int, default=0,
                    help="In train_backbone mode, keep backbone frozen for first N epochs, then unfreeze.")
    tp.add_argument("--init_backbone_path", type=str, default=None,
                    help="Load only backbone weights from a checkpoint (file or directory), useful for prompt/LoRA tuning.")
    tp.add_argument("--init_backbone_best", action="store_true", default=False,
                    help="If init_backbone_path is a directory, prefer gqp_model_best.pt (legacy naming compatible).")
    tp.add_argument("--init_backbone_strict", action="store_true", default=False,
                    help="Use strict=True when loading backbone weights (default False allows head mismatch).")
    tp.add_argument("--use_lora", action="store_true", default=False,
                    help="Enable LoRA adapters on backbone (auto-selects common attention projection layers by default).")
    tp.add_argument("--lora_r", type=int, default=8)
    tp.add_argument("--lora_alpha", type=int, default=16)
    tp.add_argument("--lora_dropout", type=float, default=0.05)
    tp.add_argument("--lora_target", type=str, default="auto",
                    help="LoRA target modules (comma-separated); 'auto' infers targets from architecture.")
    tp.add_argument("--lora_bias", type=str, default="none",
                    choices=["none", "lora_only", "all"],
                    help="LoRA bias training strategy.")

    tp.add_argument("--prompt_ortho_lambda", type=float, default=0.0, help="Prompt orthogonality regularization weight.")
    tp.add_argument("--attn_sparse_lambda", type=float, default=0.0, help="Attention sparsity regularization (negative entropy).")
    tp.add_argument("--attn_smooth_lambda", type=float, default=0.0, help="Attention smoothness regularization on adjacent-token differences.")

    # Data augmentation / mixup
    tp.add_argument("--aug_random_replace_prob", type=float, default=0.0)
    tp.add_argument("--aug_random_mask_prob", type=float, default=0.0)
    tp.add_argument("--mixup_alpha", type=float, default=0.0)

    # Multi-task and extra features
    tp.add_argument("--num_tasks", type=int, default=1)
    tp.add_argument("--use_extra_features", action="store_true", default=False)
    tp.add_argument("--extra_feature_hidden", type=int, default=32)

    # Multi-task joint mode arguments
    tp.add_argument("--multitask_mode", type=str, default="none",
                    choices=["none", "joint"],
                    help="none: single-task / legacy multi-output; joint: shared backbone with one CLS head per task.")
    tp.add_argument("--task_names", type=str, default="hemo,nf,sol",
                    help="Task names for joint mode (comma-separated, e.g. hemo,nf,sol).")
    tp.add_argument("--balance_tasks", action="store_true", default=False,
                    help="In joint mode, balance per-task sample counts within each batch.")
    tp.add_argument("--save_val_attn", type=str, default=None,
                    help="Output path for one validation attention heatmap example.")
    tp.add_argument("--save_val_attn_idx", type=int, default=0,
                    help="Validation sample index for saving an attention heatmap.")
    tp.add_argument("--save_val_attn_dir", type=str, default=None,
                    help="Directory for saving first N validation attention heatmaps (attn_{idx}.png).")
    tp.add_argument("--save_val_attn_count", type=int, default=0,
                    help="Number of validation samples to save as attention heatmaps (starting from index 0).")
    tp.add_argument("--train_subset_pct", type=float, default=100.0,
                    help="Train using only the first X%% of training samples (order preserved; 100 uses all samples).")

    # calibrate
    cp = sub.add_parser("calibrate", help="Fit temperature + threshold on validation split")
    cp.add_argument("--model_dir", type=str, required=True)
    cp.add_argument("--val_json", type=str, required=True)
    cp.add_argument("--esm_arch", type=str, default=None,
                    choices=[None, "auto", "esm2", "bert", "roberta", "protbert", "prott5", "llm2vec"])

    # eval
    ep = sub.add_parser("eval", help="Evaluate (with optional calibration)")
    ep.add_argument("--model_dir", type=str, required=True)
    ep.add_argument("--test_json", type=str, required=True)
    ep.add_argument("--calib_json", type=str, default=None)
    ep.add_argument("--esm_arch", type=str, default=None,
                    choices=[None, "auto", "esm2", "bert", "roberta", "protbert", "prott5", "llm2vec"])
    ep.add_argument("--task_type", type=str, default="auto", choices=["auto", "classification", "regression"])
    ep.add_argument("--multitask_mode", type=str, default="none",
                    choices=["none", "joint"],
                    help="Same as training: 'joint' means multitask JSONL with multiple heads.")
    ep.add_argument("--task_names", type=str, default="hemo,nf,sol",
                    help="Task names for multitask eval JSONL (comma-separated).")
    ep.add_argument("--save_attn_example", type=str, default=None,
                    help="Save one attention heatmap example during evaluation to this path.")
    ep.add_argument("--save_attn_example_idx", type=int, default=0,
                    help="Sample index used for saving the attention heatmap.")
    ep.add_argument("--save_attn_examples_dir", type=str, default=None,
                    help="Directory for saving multiple attention heatmaps (attn_{idx}.png).")
    ep.add_argument("--save_attn_examples_count", type=int, default=0,
                    help="Number of samples to save (starting from index 0).")

    # viz
    vp = sub.add_parser("viz", help="Visualization: feature importance")
    vp.add_argument("--model_dir", type=str, required=True)
    vp.add_argument("--out_dir", type=str, required=True)

    return p


def main():
    parser = build_argparser()
    args = parser.parse_args()

    if args.cmd == "prepare":
        prepare_from_npz(args.data_root, args.task, args.out_dir)
        return

    if args.cmd == "train":
        multitask_mode = getattr(args, "multitask_mode", "none")
        task_type = str(getattr(args, "task_type", "classification") or "classification").lower()
        if task_type == "regression":
            if str(getattr(args, "early_stop_metric", "") or "").lower() in {"accuracy", "f1", "balanced_accuracy"}:
                args.early_stop_metric = "rmse"
            if str(getattr(args, "loss", "") or "").lower() in {"bce", "focal", "cb_focal"}:
                args.loss = "mse"
        if int(getattr(args, "val_every", 1)) <= 0 and int(getattr(args, "early_stop_patience", 0)) > 0:
            print("[train] val_every=0 -> disable early stopping (early_stop_patience=0)")
            args.early_stop_patience = 0

        if multitask_mode == "joint":
            task_names_list = [s.strip() for s in args.task_names.split(",") if s.strip()]
            if not task_names_list:
                task_names_list = ["hemo", "nf", "sol"]
            if task_type == "regression":
                train_seqs, y_tr = load_jsonl_multitask_regression(args.train_json, task_names_list)
                val_seqs, y_va = load_jsonl_multitask_regression(args.val_json, task_names_list)
            else:
                train_seqs, y_tr = load_jsonl_multitask(args.train_json, task_names_list)
                val_seqs, y_va = load_jsonl_multitask(args.val_json, task_names_list)
            num_tasks = len(task_names_list)
        else:
            if task_type == "regression":
                train_seqs, y_tr = load_jsonl_regression(args.train_json)
                val_seqs, y_va = load_jsonl_regression(args.val_json)
            else:
                train_seqs, y_tr = load_jsonl_sequences(args.train_json)
                val_seqs, y_va = load_jsonl_sequences(args.val_json)
            num_tasks = args.num_tasks if args.num_tasks > 0 else 1
            if num_tasks <= 1:
                task_names_list = ["task"]
                num_tasks = 1
            else:
                task_names_list = [f"task{i}" for i in range(num_tasks)]

        train_seqs, y_tr = _subset_train_data(train_seqs, y_tr, getattr(args, "train_subset_pct", 100.0))
        _report_label_stats(y_tr, task_names_list if multitask_mode == "joint" else None, prefix="train", task_type=task_type)

        cfg = TrainConfig(
            task_type=task_type,
            cls_hidden=args.cls_hidden,
            cls_dropout=args.cls_dropout,
            cls_layers=args.cls_layers,
            attn_temperature=args.attn_temperature,
            attn_topk=args.attn_topk,
            attn_entropy_lambda=args.attn_entropy_lambda,
            attn_heads=args.attn_heads,
            attn_activation=args.attn_activation,
            gated=args.gated,
            gate_stopgrad=args.gate_stopgrad,
            attn_learn_temp=args.attn_learn_temp,
            pool_concat=args.pool_concat,
            pool_type=args.pool_type,
            prompt_tokens=args.prompt_tokens,
            lr=args.lr,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
            output_dir=args.out_dir,
            train_subset_pct=args.train_subset_pct,
            lr_scheduler=args.lr_scheduler,
            warmup_ratio=args.warmup_ratio,
            warmup_steps=args.warmup_steps,
            max_grad_norm=args.max_grad_norm,
            min_lr=args.min_lr,
            val_every=args.val_every,
            early_stop_patience=args.early_stop_patience,
            early_stop_metric=args.early_stop_metric,
            amp=args.amp,
            amp_dtype=args.amp_dtype,
            use_tqdm=True,
            use_rich=True,
            tqdm_update_every=args.tqdm_update_every,
            token_prefetch=args.token_prefetch,
            loss=args.loss,
            focal_gamma=args.focal_gamma,
            alpha_pos=args.alpha_pos,
            cb_beta=args.cb_beta,
            balanced_batch=args.balanced_batch,
            uniform_sample_by=args.uniform_sample_by,
            uniform_bins=args.uniform_bins,
            uniform_strict=args.uniform_strict,
            steps_per_epoch=args.steps_per_epoch,
            r_drop_alpha=args.r_drop_alpha,
            swa_start=args.swa_start,
            swa_lr=args.swa_lr,
            esm_backend=args.esm_backend,
            esm_model=args.esm_model,
            esm_arch=args.esm_arch,
            esm_cache_dir=args.esm_cache_dir,
            esm_embed_batch_size=args.esm_embed_batch_size,
            esm_fp16=args.esm_fp16,
            esm_max_len=args.esm_max_len,
            esm_use_input_embedding_only=args.esm_use_input_embedding_only,
            train_backbone=args.train_backbone,
            backbone_freeze_epochs=args.backbone_freeze_epochs,
            init_backbone_path=args.init_backbone_path or "",
            init_backbone_best=args.init_backbone_best,
            init_backbone_strict=args.init_backbone_strict,
            use_lora=args.use_lora,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lora_target_modules=getattr(args, "lora_target", "auto"),
            lora_bias=args.lora_bias,
            prompt_ortho_lambda=args.prompt_ortho_lambda,
            attn_sparse_lambda=args.attn_sparse_lambda,
            attn_smooth_lambda=args.attn_smooth_lambda,
            aug_random_replace_prob=args.aug_random_replace_prob,
            aug_random_mask_prob=args.aug_random_mask_prob,
            mixup_alpha=args.mixup_alpha,
            num_tasks=num_tasks,
            use_extra_features=args.use_extra_features,
            extra_feature_hidden=args.extra_feature_hidden,
            multitask_mode=multitask_mode,
            task_names=task_names_list,
            balance_tasks=(args.balance_tasks if multitask_mode == "joint" else False),
            save_val_attn=args.save_val_attn or "",
            save_val_attn_idx=args.save_val_attn_idx,
            save_val_attn_dir=args.save_val_attn_dir or "",
            save_val_attn_count=args.save_val_attn_count,
        )
        net = train_attn_mlp(train_seqs, y_tr, val_seqs, y_va, cfg)
        if task_type == "regression":
            m = evaluate_attn_mlp_regression(
                net, val_seqs, y_va, device=cfg.device, batch_size=cfg.batch_size,
                save_attn_example_path=args.save_val_attn, save_attn_example_idx=args.save_val_attn_idx,
                save_attn_examples_dir=args.save_val_attn_dir, save_attn_examples_count=args.save_val_attn_count
            )
        else:
            m = evaluate_attn_mlp(
                net, val_seqs, y_va, calib=None, device=cfg.device, batch_size=cfg.batch_size,
                save_attn_example_path=args.save_val_attn, save_attn_example_idx=args.save_val_attn_idx,
                save_attn_examples_dir=args.save_val_attn_dir, save_attn_examples_count=args.save_val_attn_count
            )
        if int(getattr(args, "val_every", 1)) <= 0:
            log_csv = os.path.join(args.out_dir, "training_log.csv")
            last_lr = ""
            last_train_loss = ""
            last_epoch = str(cfg.epochs)
            try:
                if os.path.isfile(log_csv):
                    with open(log_csv, "r", encoding="utf-8", newline="") as f:
                        reader = csv.DictReader(f)
                        last = None
                        for row in reader:
                            if row and any(v is not None and str(v).strip() != "" for v in row.values()):
                                last = row
                        if last:
                            last_lr = str(last.get("lr", "") or "")
                            last_train_loss = str(last.get("train_loss", "") or "")
                            last_epoch = str(last.get("epoch", last_epoch) or last_epoch)
                with open(log_csv, "a", encoding="utf-8", newline="") as f:
                    if task_type == "regression":
                        csv.writer(f).writerow(
                            [
                                last_epoch,
                                last_lr,
                                last_train_loss,
                                f"{m['rmse']:.6f}",
                                f"{m['mae']:.6f}",
                                f"{m['r2']:.6f}",
                                f"{m['pearson']:.6f}",
                                "",
                            ]
                        )
                    else:
                        csv.writer(f).writerow(
                            [
                                last_epoch,
                                last_lr,
                                last_train_loss,
                                f"{m['accuracy']:.6f}",
                                f"{m['f1']:.6f}",
                                f"{m['balanced_accuracy']:.6f}",
                                f"{m['roc_auc']:.6f}",
                                f"{m['ap']:.6f}",
                                "",
                            ]
                        )
            except Exception as e:
                print(f"[train] WARN failed to append final eval to training_log.csv: {e}")
        if task_type == "regression":
            print(
                f"[VAL/reg] n={m['n']} rmse={m['rmse']:.6f} mae={m['mae']:.6f} "
                f"r2={m['r2']:.6f} pearson={m['pearson']:.6f}"
            )
        else:
            print(
                f"[VAL] n={m['n']} acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
                f"bacc={m['balanced_accuracy']:.4f} mcc={m['mcc']:.4f} "
                f"auroc={m['auroc']:.4f} pr_auc={m['pr_auc']:.4f} conf={m['avg_confidence']:.4f}"
            )
        return

    if args.cmd == "calibrate":
        net, cfg, _ = load_checkpoint(args.model_dir, prefer_best=True)
        if str(getattr(cfg, "task_type", "classification") or "classification").lower() == "regression":
            raise ValueError("calibrate is only supported for classification models")
        if args.esm_arch is not None:
            cfg.esm_arch = args.esm_arch
        val_seqs, yv = load_jsonl_sequences(args.val_json)
        device = resolve_device(cfg.device)
        net.to(device)
        net.eval()

        all_logits = []
        with torch.no_grad():
            for i in range(0, len(val_seqs), cfg.batch_size):
                batch = val_seqs[i:i + cfg.batch_size]
                logits, _ = net(batch)
                logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp_(-30.0, 30.0)
                all_logits.append(logits.detach().cpu())
        logits = torch.cat(all_logits, dim=0)

        T, tau = fit_temperature_and_threshold(
            logits, yv,
            metric=cfg.early_stop_metric if cfg.early_stop_metric in {"accuracy", "f1", "balanced_accuracy"} else "accuracy"
        )
        calib = {"temperature": float(T), "threshold": float(tau), "metric": cfg.early_stop_metric}
        with open(os.path.join(args.model_dir, "calib.json"), "w") as f:
            json.dump(calib, f, indent=2)
        print(f"[calibrate] saved -> {os.path.join(args.model_dir, 'calib.json')}")
        return

    if args.cmd == "eval":
        net, cfg, _ = load_checkpoint(args.model_dir, prefer_best=True)
        if args.esm_arch is not None:
            cfg.esm_arch = args.esm_arch
        task_type = str(getattr(args, "task_type", "auto") or "auto").lower()
        if task_type == "auto":
            task_type = str(getattr(cfg, "task_type", "classification") or "classification").lower()

        multitask_mode = getattr(args, "multitask_mode", "none")
        if multitask_mode == "joint":
            task_names_list = [s.strip() for s in args.task_names.split(",") if s.strip()]
            if not task_names_list:
                task_names_list = getattr(cfg, "task_names", None) or ["hemo", "nf", "sol"]
            if task_type == "regression":
                test_seqs, yte = load_jsonl_multitask_regression(args.test_json, task_names_list)
            else:
                test_seqs, yte = load_jsonl_multitask(args.test_json, task_names_list)
            cfg.num_tasks = len(task_names_list)
            cfg.task_names = task_names_list
        else:
            if task_type == "regression":
                test_seqs, yte = load_jsonl_regression(args.test_json)
            else:
                test_seqs, yte = load_jsonl_sequences(args.test_json)

        if task_type == "regression":
            m = evaluate_attn_mlp_regression(
                net, test_seqs, yte, device=cfg.device, batch_size=cfg.batch_size,
                save_attn_example_path=args.save_attn_example, save_attn_example_idx=args.save_attn_example_idx,
                save_attn_examples_dir=args.save_attn_examples_dir, save_attn_examples_count=args.save_attn_examples_count
            )
            print(
                f"[TEST/reg] n={m['n']} rmse={m['rmse']:.6f} mae={m['mae']:.6f} "
                f"r2={m['r2']:.6f} pearson={m['pearson']:.6f}"
            )
        else:
            calib = None
            cj = args.calib_json or os.path.join(args.model_dir, "calib.json")
            if os.path.isfile(cj):
                with open(cj, "r") as f:
                    calib = json.load(f)
            m = evaluate_attn_mlp(
                net, test_seqs, yte, calib=calib, device=cfg.device, batch_size=cfg.batch_size,
                save_attn_example_path=args.save_attn_example, save_attn_example_idx=args.save_attn_example_idx,
                save_attn_examples_dir=args.save_attn_examples_dir, save_attn_examples_count=args.save_attn_examples_count
            )
            print(
                f"[TEST] n={m['n']} acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
                f"bacc={m['balanced_accuracy']:.4f} mcc={m['mcc']:.4f} "
                f"auroc={m['auroc']:.4f} pr_auc={m['pr_auc']:.4f} conf={m['avg_confidence']:.4f}"
            )
        return

    if args.cmd == "viz":
        net, cfg, _ = load_checkpoint(args.model_dir, prefer_best=True)
        plot_feature_importance(net, os.path.join(args.out_dir, "imp"), feature_names=None)
        return


if __name__ == "__main__":
    main()
