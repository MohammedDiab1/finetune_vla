#!/usr/bin/env bash
# MolmoAct 2 (Ai2, 5B) via LeRobot — recipe: LoRA on the VLM, action expert FULLY trained (default).
#
# Requirements
#   GPU     LoRA: ~24 GB    action expert only: ~17 GB    full: ~48 GB+
#   Data    LeRobotDataset v3 (cameras + state + actions + task text)
#   Setup   pip install lerobot   (a version that ships policy.type=molmoact2)
#
# train_mode_vlm: lora (default, best for small datasets) | freeze | fft (large datasets)
set -euo pipefail

DATASET=${DATASET:-your_hf_user/your_dataset}
BASE=${BASE:-allenai/MolmoAct2}            # or allenai/MolmoAct2-SO100_101 for SO-100/101 arms
OUT=${OUT:-outputs/molmoact2_my_robot}

lerobot-train \
  --dataset.repo_id="$DATASET" \
  --policy.type=molmoact2 \
  --policy.checkpoint_path="$BASE" \
  --policy.action_mode=continuous \
  --policy.train_mode_vlm=lora \
  --policy.chunk_size=10 --policy.n_action_steps=10 \
  --batch_size=16 --steps=10000 \
  --output_dir="$OUT"

# Run on the robot:
#   lerobot-rollout --policy.path="$OUT"/checkpoints/last/pretrained_model --robot.type=<your robot> ...
