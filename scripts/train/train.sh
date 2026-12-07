#!/bin/bash
# STAMPlus-2B: full fine-tuning of Qwen2-VL-2B-Instruct on the mixture of configs/train.json.
#   bash scripts/train/train.sh                                                   # one node, 8 GPUs
#   NNODES=3 NODE_RANK=$RANK MASTER_ADDR=$MASTER bash scripts/train/train.sh      # run on every node
# An optimizer step takes TOTAL_MICRO micro-batches of at most 4 samples (global batch 96); the gradient
# accumulation follows from the number of GPUs, which has to divide TOTAL_MICRO.
set -euo pipefail
cd "$(dirname "$0")/../.."
NNODES=${NNODES:-1}; NODE_RANK=${NODE_RANK:-0}; MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}; MASTER_PORT=${MASTER_PORT:-29500}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
OUT=${OUT:-runs/stamplus-2b}
TOTAL_MICRO=24
NGPU=$(( NNODES * GPUS_PER_NODE ))
ACCUM=$(( TOTAL_MICRO / NGPU ))
[ $(( ACCUM * NGPU )) -eq $TOTAL_MICRO ] || { echo "TOTAL_MICRO=$TOTAL_MICRO is not divisible by $NGPU GPUs"; exit 1; }
mkdir -p "$OUT"
accelerate launch --multi_gpu --num_machines "$NNODES" --machine_rank "$NODE_RANK" --num_processes "$NGPU" \
    --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" --mixed_precision bf16 \
    -m train.main --data_config configs/train.json --output_dir "$OUT" \
    --lr 3e-5 --warmup_ratio 0.03 --epochs 5 --max_samples 4 --max_tokens 12186 --grad_accum "$ACCUM" \
    --response_only_loss --strip_image_tag --fast --resume --save_steps 1000 \
    2>&1 | tee -a "$OUT/train_node$NODE_RANK.log"
