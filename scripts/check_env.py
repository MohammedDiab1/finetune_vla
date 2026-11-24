"""
Check your machine and print which model + recipe combinations should fit.

    python scripts/check_env.py

The memory figures are the published floors from each project's own docs
(see README "Requirements"); real usage depends on batch size, image count and
precision, so treat them as a starting point.
"""

import platform
import shutil

# (model, recipe, approximate minimum VRAM in GB, note)
RECIPES = [
    ("SmolVLA (450M)",    "full",                  16, "LeRobot; no official floor, docs run it on Colab"),
    ("MolmoAct 2 (5B)",   "action expert only",    17, "LeRobot --policy.train_mode_vlm=freeze"),
    ("MolmoAct 2 (5B)",   "LoRA VLM + full head",  21, "LeRobot default (train_mode_vlm=lora)"),
    ("pi0 / pi0.5",       "LoRA (JAX, openpi)",    23, "openpi gemma_2b_lora + gemma_300m_lora"),
    ("OpenVLA-OFT (7B)",  "LoRA r=32",             25, "batch 1; ~62 GB at batch 8"),
    ("OpenVLA (7B)",      "LoRA r=32",             27, "small batch"),
    ("GR00T N1.7 (3B)",   "frozen backbone",       40, "projector + diffusion head train"),
    ("MolmoAct 2 (5B)",   "full",                  49, "both action modes"),
    ("pi0 / pi0.5",       "full",                  70, "A100 80GB / H100"),
]


def gpu_info():
    try:
        import torch
    except ImportError:
        return None, "PyTorch not installed (pip install torch)"
    if not torch.cuda.is_available():
        return [], f"PyTorch {torch.__version__}, no CUDA GPU visible"
    gpus = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        gpus.append((p.name, p.total_memory / 1024 ** 3))
    return gpus, f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}"


def main():
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    gpus, note = gpu_info()
    print(note)
    disk = shutil.disk_usage(".").free / 1024 ** 3
    print(f"Free disk here: {disk:.0f} GB (checkpoints are 1-15 GB each, datasets often more)")

    if not gpus:
        print("\nNo GPU: you can still run the MuJoCo demo on CPU (python -m minivla.finetune_demo),")
        print("then rent a GPU for real models. 24 GB covers SmolVLA, MolmoAct 2 LoRA and pi0.5 LoRA.")
        return

    best = max(mem for _, mem in gpus)
    for name, mem in gpus:
        print(f"GPU: {name}, {mem:.0f} GB")
    print(f"\nWith {best:.0f} GB on one GPU:")
    for model, recipe, need, why in RECIPES:
        mark = "fits " if best >= need else "needs"
        print(f"  [{mark}] {model:<18} {recipe:<22} ~{need:>2} GB  {why}")
    print("\nIf it doesn't fit: lower the batch size, use gradient accumulation, freeze more, or add GPUs (FSDP).")


if __name__ == "__main__":
    main()
