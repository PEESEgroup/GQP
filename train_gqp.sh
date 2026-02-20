#!/usr/bin/env bash
set -euo pipefail

# Prompt + ESM2 training for hemo/sol/nf
#
# Usage:
#   bash train_gqp.sh
#   GPU_ID=0 bash train_gqp.sh
#   GPU_IDS="0,1,2" bash train_gqp.sh
#   RUN_MODE=head_only EPOCHS=20 LR=1e-3 bash train_gqp.sh
#   TASKS="hemo sol" bash train_gqp.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

TASKS=${TASKS:-"hemo sol nf"}
MODEL_NAME=${MODEL_NAME:-"facebook/esm2_t33_650M_UR50D"}
RUN_ROOT=${RUN_ROOT:-"runs/gqp_finetune/esm2_t33_650M_UR50D"}
GPU_ID=${GPU_ID:-""}
GPU_IDS=${GPU_IDS:-""}

# run mode:
#   finetune  -> train backbone (default)
#   head_only -> train prompt/head only
#   two_stage -> train backbone with warmup freeze (stage-1 head, stage-2 full)
RUN_MODE=${RUN_MODE:-"finetune"}

SEED=${SEED:-42}
BATCH_SIZE=${BATCH_SIZE:-16}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-2}
PROMPT_TOKENS=${PROMPT_TOKENS:-4}

# Defaults by mode; can still override by env
if [[ "${RUN_MODE}" == "head_only" ]]; then
  EPOCHS_DEFAULT=20
  LR_DEFAULT=1e-3
  TRAIN_BACKBONE_FLAG=""
  BACKBONE_FREEZE_EPOCHS_DEFAULT=0
elif [[ "${RUN_MODE}" == "two_stage" ]]; then
  EPOCHS_DEFAULT=50
  LR_DEFAULT=1e-5
  TRAIN_BACKBONE_FLAG="--train_backbone"
  BACKBONE_FREEZE_EPOCHS_DEFAULT=8
else
  EPOCHS_DEFAULT=50
  LR_DEFAULT=1e-5
  TRAIN_BACKBONE_FLAG="--train_backbone"
  BACKBONE_FREEZE_EPOCHS_DEFAULT=0
fi

EPOCHS=${EPOCHS:-${EPOCHS_DEFAULT}}
LR=${LR:-${LR_DEFAULT}}
BACKBONE_FREEZE_EPOCHS=${BACKBONE_FREEZE_EPOCHS:-${BACKBONE_FREEZE_EPOCHS_DEFAULT}}

run_cmd() {
  local gpu_id="$1"
  shift

  if [[ -n "${gpu_id}" ]]; then
    CUDA_VISIBLE_DEVICES="${gpu_id}" "$@"
  else
    "$@"
  fi
}

train_one_task() {
  local task="$1"
  local gpu_id="$2"

  TRAIN_JSON="data_jsonl/${task}/train.jsonl"
  VAL_JSON="data_jsonl/${task}/val.jsonl"
  OUT_DIR="${RUN_ROOT}/${task}_retrain"

  if [[ ! -f "${TRAIN_JSON}" ]]; then
    echo "[error] train json not found: ${TRAIN_JSON}" >&2
    exit 1
  fi
  if [[ ! -f "${VAL_JSON}" ]]; then
    echo "[error] val json not found: ${VAL_JSON}" >&2
    exit 1
  fi

  mkdir -p "${OUT_DIR}"
  echo "[train] task=${task} mode=${RUN_MODE} out=${OUT_DIR}"

  cmd=(
    python train.py train
    --train_json "${TRAIN_JSON}"
    --val_json "${VAL_JSON}"
    --out_dir "${OUT_DIR}"
    --esm_backend hf
    --esm_model "${MODEL_NAME}"
    --pool_type prompt
    --prompt_tokens "${PROMPT_TOKENS}"
    --attn_activation softmax
    --attn_temperature 0.1
    --attn_topk 0
    --cls_hidden 256
    --cls_layers 2
    --cls_dropout 0.1
    --epochs "${EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --lr "${LR}"
    --weight_decay "${WEIGHT_DECAY}"
    --lr_scheduler cosine_warmup
    --warmup_ratio 0.1
    --min_lr 1e-6
    --loss focal
    --early_stop_metric accuracy
    --seed "${SEED}"
    --backbone_freeze_epochs "${BACKBONE_FREEZE_EPOCHS}"
  )

  if [[ -n "${TRAIN_BACKBONE_FLAG}" ]]; then
    cmd+=("${TRAIN_BACKBONE_FLAG}")
  fi

  run_cmd "${gpu_id}" "${cmd[@]}"

  echo "[eval] task=${task}"
  run_cmd "${gpu_id}" python train.py eval \
    --model_dir "${OUT_DIR}" \
    --test_json "${VAL_JSON}"
}

worker_loop() {
  local worker_idx="$1"
  local gpu_id="$2"
  local workers="$3"

  for ((i=worker_idx; i<${#TASK_ARRAY[@]}; i+=workers)); do
    train_one_task "${TASK_ARRAY[i]}" "${gpu_id}"
  done
}

IFS=' ' read -r -a TASK_ARRAY <<< "${TASKS}"

GPU_LIST=()
if [[ -n "${GPU_ID}" ]]; then
  GPU_LIST=("${GPU_ID}")
elif [[ -n "${GPU_IDS}" ]]; then
  IFS=', ' read -r -a GPU_LIST <<< "${GPU_IDS}"
elif command -v nvidia-smi >/dev/null 2>&1; then
  while IFS= read -r gpu; do
    [[ -n "${gpu}" ]] && GPU_LIST+=("${gpu}")
  done < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi

if [[ ${#GPU_LIST[@]} -eq 0 ]]; then
  # No GPU detected or requested; run all tasks serially on default device.
  GPU_LIST=("")
fi

echo "[plan] tasks=${#TASK_ARRAY[@]} gpus=${#GPU_LIST[@]} gpu_ids=${GPU_LIST[*]:-default}"

if [[ ${#GPU_LIST[@]} -eq 1 ]]; then
  for task in "${TASK_ARRAY[@]}"; do
    train_one_task "${task}" "${GPU_LIST[0]}"
  done
else
  for idx in "${!GPU_LIST[@]}"; do
    worker_loop "${idx}" "${GPU_LIST[idx]}" "${#GPU_LIST[@]}" &
  done
  wait
fi

echo "[done] all tasks finished."
