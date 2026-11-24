#!/usr/bin/env bash
# pi0.5 with openpi (Physical Intelligence): LoRA on the VLM and the action expert,
# or full fine-tuning if you have the memory.
#
# Where these commands come from
#   README: https://github.com/Physical-Intelligence/openpi
#           (section "Fine-Tuning Base Models on Your Own Data": convert, compute norm stats, train, serve)
#   LoRA training is JAX-only; the PyTorch path does not support LoRA.
#
# Requirements
#   GPU     LoRA: > 22.5 GB (e.g. RTX 4090)   Full: > 70 GB (A100 80GB / H100)
#   Data    a LeRobot dataset (cameras + state + actions + task text)
#   Setup   git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi
#           cd openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync
#
# Step 0: add a TrainConfig for your robot to src/openpi/training/config.py.
#         configs/openpi_pi05_lora_config.py in this repo is a starting point.
set -euo pipefail

CONFIG=${CONFIG:-pi05_my_robot_lora}
EXP=${EXP:-run1}

# Step 1: normalization statistics for YOUR data (actions/state are normalized with these).
uv run scripts/compute_norm_stats.py --config-name "$CONFIG"

# Step 2: train. The memory fraction lets JAX use most of the GPU.
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py "$CONFIG" --exp-name="$EXP" --overwrite

# Step 3: serve the checkpoint and connect your robot client to it.
#   uv run scripts/serve_policy.py policy:checkpoint \
#     --policy.config="$CONFIG" --policy.dir=checkpoints/"$CONFIG"/"$EXP"/<step>
#
# Keep assets/<your data>/norm_stats.json with the checkpoint: inference needs it.
