#!/usr/bin/env bash
# SmolVLA (Hugging Face, 450M) via LeRobot — recipe: FULL fine-tune (the model is small).
#
# Requirements
#   GPU     one GPU; about 4 h for 20k steps on an A100; also runs on Colab
#   Data    LeRobotDataset v3; ~50 demos per task recommended (25 was too few)
#   Setup   pip install "lerobot[smolvla]"
set -euo pipefail

DATASET=${DATASET:-your_hf_user/your_dataset}
OUT=${OUT:-outputs/smolvla_my_robot}

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id="$DATASET" \
  --batch_size=64 --steps=20000 \
  --output_dir="$OUT" \
  --policy.device=cuda

# Use the same task wording at test time as in your recordings.
