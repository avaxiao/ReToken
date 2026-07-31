#!/bin/bash
# ============================================================
# ReToken training on InternVL3.5-8B (OpenGVLab/InternVL3_5-8B),
# frozen VLM, class-balanced BCE retrieval loss only.
# Mirrors qwen-vl-finetune/scripts/retoken_sft_qwen3_8b.sh.
#
#   cd ${RETOKEN_ROOT}/InternVL-ReToken/internvl_chat
#   bash ../scripts/train_internvl3_5_8b_retoken.sh
# ============================================================
set -e

# Repo root, located from this script -- nothing to export.
RETOKEN_ROOT=${RETOKEN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}

# Run this inside the environment from the README's Installation section. A

# --- repo paths (run from internvl_chat so `internvl` + `retoken` import) ---
cd "$(dirname "$0")/../internvl_chat"
# torchrun runs the entry by file path, which puts retoken/ (not internvl_chat/)
# on sys.path[0]; add internvl_chat so `import retoken` and `import internvl` work.
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

MODEL="OpenGVLab/InternVL3_5-8B"
# Training annotations; override ANNO to point at your own file.
ANNO="${ANNO:-${DATA_ROOT:?set DATA_ROOT (see README)}/gated_retriever/retoken_simple_single_conv_filtered.json}"
RETRIEVAL_LAYER_IDX=""          # "" = last layer (35), read from config
LOSS_TYPE=${LOSS_TYPE:-retrieval}   # 'retrieval' (BCE only) or 'combination' (BCE+LM)
RETRIEVER_LR=3e-4
SEED=${SEED:-42}
# No DeepSpeed: a frozen 8.5B model + ~4M trainable params fits on one H100, and
# dropping it avoids the fragile fused_adam JIT build. Plain torch AdamW.

# GPUS is a CUDA_VISIBLE_DEVICES list (not a count); NPROC is the process count.
GPUS=${GPUS:-0}
NPROC=${NPROC:-1}
# 8 x 8 = effective batch 64; peak ~51GB with gradient checkpointing.
PER_DEVICE_BS=${PER_DEVICE_BS:-8}
GRAD_ACCUM=${GRAD_ACCUM:-8}

RUN_NAME="internvl3_5_8b_retoken_BCE_frozen"
# Checkpoints land here; override the whole path with OUTPUT_DIR=...
OUTPUT_DIR=${OUTPUT_DIR:-"${RETOKEN_ROOT}/checkpoints/internvl3_5_8b/${RUN_NAME}"}
export WANDB_PROJECT=${WANDB_PROJECT:-"ReToken"}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}

echo "============================================"
echo "  Run:    ${RUN_NAME}"
echo "  Model:  ${MODEL}"
echo "  Retrieval layer: ${RETRIEVAL_LAYER_IDX:-last(35)}"
echo "  LR:     ${RETRIEVER_LR}   eff-bs: $((PER_DEVICE_BS*GRAD_ACCUM))  (=${PER_DEVICE_BS}x${GRAD_ACCUM})"
echo "  Output: ${OUTPUT_DIR}"
echo "============================================"

ARGS=(
    --model_name_or_path "${MODEL}"
    --retrieval_layer_idx "${RETRIEVAL_LAYER_IDX}"
    --loss_type "${LOSS_TYPE}"
    --anno_path "${ANNO}"
    --data_root "${DATA_ROOT}"
    --max_images 30
    --template_name "internvl2_5"
    --output_dir "${OUTPUT_DIR}"
    --num_train_epochs 3
    --per_device_train_batch_size "${PER_DEVICE_BS}"
    --gradient_accumulation_steps "${GRAD_ACCUM}"
    --learning_rate "${RETRIEVER_LR}"
    --weight_decay 0
    --warmup_ratio 0.03
    --lr_scheduler_type "cosine"
    --max_grad_norm 1
    --bf16 True
    --gradient_checkpointing True
    --save_strategy "epoch"
    --save_total_limit 4
    --logging_steps 1
    --dataloader_num_workers 4
    --seed "${SEED}"
    --run_name "${RUN_NAME}"
    --optim adamw_torch
    --report_to wandb
)

CUDA_VISIBLE_DEVICES="${GPUS}" \
torchrun --nproc_per_node="${NPROC}" --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    retoken/train_internvl_retoken.py "${ARGS[@]}"

echo "Output directory: ${OUTPUT_DIR}"
