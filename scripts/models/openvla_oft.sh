#!/usr/bin/env bash
# OpenVLA-OFT (7B) — recipe: LoRA r=32 + a new continuous (L1) action head, action chunks.
# A well-documented baseline; newer models above are usually better starting points.
#
# Requirements
#   GPU     ~25 GB at batch 1, ~62 GB at batch 8 per GPU
#   Data    RLDS format; record at 5-10 Hz and drop idle frames
#   Setup   git clone https://github.com/moojink/openvla-oft && cd openvla-oft && pip install -e .
#
# Flags follow the repo's LIBERO.md / ALOHA.md; run `python vla-scripts/finetune.py --help` to confirm.
set -euo pipefail

DATA_ROOT=${DATA_ROOT:-/data/rlds}
DATASET=${DATASET:-my_robot_dataset}
RUNS=${RUNS:-./runs}

torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vla_path openvla/openvla-7b \
  --data_root_dir "$DATA_ROOT" \
  --dataset_name "$DATASET" \
  --run_root_dir "$RUNS" \
  --use_l1_regression True \
  --use_diffusion False \
  --num_images_in_input 2 \
  --use_proprio True \
  --batch_size 8 \
  --learning_rate 5e-4 \
  --image_aug True \
  --lora_rank 32 \
  --max_steps 150005 \
  --save_freq 10000
