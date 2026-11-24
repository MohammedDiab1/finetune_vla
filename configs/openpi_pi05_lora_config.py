# A starting TrainConfig for pi0.5 LoRA fine-tuning in openpi.
# Paste it into the _CONFIGS list in openpi/src/openpi/training/config.py
# (where TrainConfig, pi0_config, DataConfig, LeRobotLiberoDataConfig and
# weight_loaders are already imported), then edit the marked lines.
#
# It follows the pattern of openpi's own LoRA examples: LoRA variants of the
# 2B PaliGemma backbone and the 300M action expert, a freeze filter that keeps
# the original weights fixed, and no EMA.

_MODEL = pi0_config.Pi0Config(
    pi05=True,
    paligemma_variant="gemma_2b_lora",        # LoRA on the vision-language backbone
    action_expert_variant="gemma_300m_lora",  # LoRA on the action expert
    action_horizon=10,                        # EDIT: actions per chunk for your control rate
)

TrainConfig(
    name="pi05_my_robot_lora",                # used by compute_norm_stats.py and train.py
    model=_MODEL,
    data=LeRobotLiberoDataConfig(             # EDIT: copy a data config whose cameras/keys match your robot
        repo_id="your_hf_user/your_dataset",  # EDIT
        base_config=DataConfig(prompt_from_task=True),
    ),
    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
    num_train_steps=30_000,
    freeze_filter=_MODEL.get_freeze_filter(),
    ema_decay=None,
)

# Full fine-tuning instead (> 70 GB GPU): use paligemma_variant="gemma_2b",
# action_expert_variant="gemma_300m", and drop freeze_filter / ema_decay.
