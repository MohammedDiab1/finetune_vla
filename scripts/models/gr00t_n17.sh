#!/usr/bin/env bash
# GR00T N1.7 (NVIDIA, 3B): fine-tune on your own robot ("NEW_EMBODIMENT").
#
# Where these commands come from
#   README:    https://github.com/NVIDIA/Isaac-GR00T            (sections "Data Format", "Fine-tuning", "Evaluation")
#   Tutorial:  getting_started/finetune_new_embodiment.md        (modality config, open-loop evaluation)
#
# Requirements
#   GPU     1 or more with 40 GB+ VRAM recommended (H100 / L40); inference needs 16 GB+
#   Access  request access to the gated backbone nvidia/Cosmos-Reason2-2B on Hugging Face,
#           then: uv run huggingface-cli login
#   Setup   git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T
#           cd Isaac-GR00T && uv sync --python 3.12
#
# Run this from the Isaac-GR00T folder.
set -euo pipefail

DATASET=${DATASET:-data/my_task}                         # GR00T-flavored LeRobot v2 dataset (has meta/modality.json)
MODALITY=${MODALITY:-examples/SO100/so100_config.py}     # copy and edit: your cameras, state/action keys, horizon
OUT=${OUT:-checkpoints/my_task}
STEPS=${STEPS:-2000}                                     # "a few thousand steps" is NVIDIA's own tip
BATCH=${BATCH:-32}                                       # as large as your GPU allows

# Step 0 (only if your dataset is in LeRobot v3 format): convert it to v2 in the helper's own environment.
#   cd scripts/lerobot_conversion && uv venv && source .venv/bin/activate
#   uv pip install -e . && python convert_v3_to_v2.py --repo-id <DATASET_REPO_ID>

# Step 1: fine-tune. Starts from the pretrained 3B weights; NEW_EMBODIMENT + the modality config
# tell the model how to read your robot's cameras, state and actions.
CUDA_VISIBLE_DEVICES=0 uv run python gr00t/experiment/launch_finetune.py \
  --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path "$DATASET" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$MODALITY" \
  --num-gpus 1 \
  --output-dir "$OUT" \
  --max-steps "$STEPS" \
  --global-batch-size "$BATCH" \
  --dataloader-num-workers 4

# Step 2: open-loop check. Replays a recorded episode and plots predicted vs. recorded actions
# (saved under /tmp/open_loop_eval). On a training episode the curves should overlap closely.
uv run python gr00t/eval/open_loop_eval.py \
  --dataset-path "$DATASET" \
  --embodiment-tag NEW_EMBODIMENT \
  --model-path "$OUT/checkpoint-$STEPS" \
  --traj-ids 0 \
  --execution-horizon 16

# Step 3: serve the policy. Your robot client connects with gr00t.policy.server_client.PolicyClient
# and calls policy.get_action(obs).
#   uv run python gr00t/eval/run_gr00t_server.py \
#     --embodiment-tag NEW_EMBODIMENT --model-path "$OUT/checkpoint-$STEPS" \
#     --device cuda:0 --host 0.0.0.0 --port 5555
#
# All other options (which parts to tune, augmentation, logging): launch_finetune.py --help
