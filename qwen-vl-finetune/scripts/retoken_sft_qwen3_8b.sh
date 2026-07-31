#!/bin/bash
# ============================================================
# ReToken training on Qwen3-VL-8B. The backbone is frozen; only the retrieval
# token, its projection and the two gate scalars train (~4.2M params).
#
#   cd ${RETOKEN_ROOT}/qwen-vl-finetune
#   bash ./scripts/retoken_sft_qwen3_8b.sh
#
# Override any of the variables below from the environment, e.g.
#   GPUS=0,1 NPROC=2 RETRIEVER_LR=1e-4 bash ./scripts/retoken_sft_qwen3_8b.sh
# ============================================================
set -uo pipefail

# Repo root, located from this script -- nothing to export.
RETOKEN_ROOT=${RETOKEN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
LLM=${LLM:-"Qwen/Qwen3-VL-8B-Instruct"}
DATASETS=${DATASETS:-"retoken_simple_single_conv_filtered%95"}
# Dataset root: image paths in the label file resolve against it.
DATA_ROOT=${DATA_ROOT:-"/path/to/datasets"}

# GPUS is a CUDA_VISIBLE_DEVICES list (not a count); NPROC is the process count.
GPUS=${GPUS:-0}
NPROC=${NPROC:-1}
BATCH_SIZE=${BATCH_SIZE:-32}
GRAD_ACCUM=${GRAD_ACCUM:-2}

# The retrieval token is supervised at one layer: 35 = the last layer of the
# 36-layer Qwen3-VL-8B decoder. "34-35" would supervise two.
RETRIEVAL_LAYER_IDX=${RETRIEVAL_LAYER_IDX:-"35-35"}
RETRIEVER_LR=${RETRIEVER_LR:-3e-4}
SEED=${SEED:-42}
DEEPSPEED=${DEEPSPEED:-"./scripts/zero2.json"}

RUN_NAME=${RUN_NAME:-"retoken_layer_${RETRIEVAL_LAYER_IDX}_lr_${RETRIEVER_LR}_seed_${SEED}"}
# Checkpoints land here; override the whole path with OUTPUT_DIR=...
OUTPUT_DIR=${OUTPUT_DIR:-"${RETOKEN_ROOT}/checkpoints/qwen3vl_8b/${RUN_NAME}"}

export WANDB_PROJECT=${WANDB_PROJECT:-"ReToken"}
export PYTHONPATH=${RETOKEN_ROOT}/qwen-vl-finetune:${PYTHONPATH:-}
# DeepSpeed compiles CUDA ops at startup and needs CUDA_HOME. Derive it from nvcc
# if the environment has not set it (on module-based clusters, load your CUDA
# toolkit module first).
if [ -z "${CUDA_HOME:-}" ]; then
    if command -v nvcc > /dev/null 2>&1; then
        CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
        export CUDA_HOME
        export PATH="${CUDA_HOME}/bin:${PATH}"
        export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
    else
        echo "WARNING: CUDA_HOME is unset and nvcc is not on PATH -- DeepSpeed will fail" >&2
        echo "         to build its ops. Load a CUDA toolkit or drop --deepspeed." >&2
    fi
fi
# Deterministic cuBLAS reductions; must be set before the first CUDA context.
export CUBLAS_WORKSPACE_CONFIG=:4096:8

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}

# "35-35" -> "35"; "34-35" -> "34 35" (the trainer takes a list of ints).
IFS='-' read -r _first _last <<< "${RETRIEVAL_LAYER_IDX}"
RETRIEVAL_LAYERS=$(seq "${_first}" "${_last}")

echo "============================================"
echo "  Run:             ${RUN_NAME}"
echo "  Model:           ${LLM}"
echo "  Dataset:         ${DATASETS}"
echo "  Data root:       ${DATA_ROOT}"
echo "  Retrieval layer: ${RETRIEVAL_LAYERS}"
echo "  Retriever LR:    ${RETRIEVER_LR}"
echo "  Batch:           ${BATCH_SIZE} x ${GRAD_ACCUM} accum on GPU(s) ${GPUS}"
echo "  Seed:            ${SEED}"
echo "  Output:          ${OUTPUT_DIR}"
echo "============================================"

CUDA_VISIBLE_DEVICES="${GPUS}" \
torchrun \
    --nproc_per_node="${NPROC}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    qwenvl/train/train_qwen.py \
    --model_name_or_path "${LLM}" \
    --dataset_use "${DATASETS}" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --deepspeed "${DEEPSPEED}" \
    `# what trains: the retriever only, supervised at RETRIEVAL_LAYERS` \
    --tune_mm_retriever True \
    --retrieve_with_V_V True \
    --retrieval_layer_idx ${RETRIEVAL_LAYERS} \
    --retriever_lr "${RETRIEVER_LR}" \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    `# optimisation` \
    --num_train_epochs 3 \
    --per_device_train_batch_size "${BATCH_SIZE}" \
    --per_device_eval_batch_size "${BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate "${RETRIEVER_LR}" \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1 \
    --bf16 \
    --gradient_checkpointing True \
    `# data: 50176 max pixels = 64 vision tokens per image after the 2x2 merge` \
    --data_flatten True \
    --max_pixels 50176 \
    --min_pixels 784 \
    --model_max_length 8192 \
    --dataloader_num_workers 4 \
    `# bookkeeping` \
    --eval_strategy steps \
    --eval_steps 500 \
    --save_strategy epoch \
    --save_total_limit 5 \
    --logging_steps 1 \
    --seed "${SEED}" \
    --run_name "${RUN_NAME}" \
    --report_to wandb

echo "Output directory: ${OUTPUT_DIR}"
echo "Evaluate it with:"
echo "  cd ${RETOKEN_ROOT} && python vhs_benchmark/main_multiple_topK.py \\"
echo "      solver=qwenvl_3_retoken solver.model_path=${OUTPUT_DIR}/<checkpoint-N>"
