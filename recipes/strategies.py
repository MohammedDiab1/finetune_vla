"""
The three fine-tuning recipes, as one reusable function for any PyTorch model.

    full    every weight trains                       (most memory, most capacity)
    lora    backbone frozen + low-rank adapters,      (less memory)
            action head fully trained
    frozen  backbone frozen, only the action head     (least memory)
            trains

In every recipe the action head trains fully: it is the part that has to learn
your robot's action space. That matches the defaults of GR00T N1.7 (frozen
backbone), MolmoAct 2 (LoRA on the VLM, action expert fully trained) and the
full fine-tunes used for small models such as SmolVLA.

Usage:

    from recipes.strategies import apply_strategy, describe

    model = apply_strategy(
        model, "lora",
        backbone_prefixes=("backbone.",),
        head_prefixes=("action_head.",),
        lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_rank=32,
    )
    print(describe(model))
"""

from typing import Iterable, Optional, Sequence

import torch.nn as nn

STRATEGIES = ("full", "lora", "frozen")


def _matches(name: str, prefixes: Iterable[str]) -> bool:
    return any(name.startswith(p) for p in prefixes)


def apply_strategy(
    model: nn.Module,
    strategy: str,
    backbone_prefixes: Sequence[str],
    head_prefixes: Sequence[str],
    lora_targets: Optional[Sequence[str]] = None,
    lora_rank: int = 16,
    lora_alpha: Optional[int] = None,
    lora_dropout: float = 0.0,
    train_backbone_norms: bool = False,
) -> nn.Module:
    """Set requires_grad (and, for 'lora', wrap with PEFT adapters). Returns the model to train."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")

    names = [n for n, _ in model.named_parameters()]
    if not any(_matches(n, head_prefixes) for n in names):
        raise ValueError(f"No parameters start with head_prefixes={tuple(head_prefixes)}. "
                         f"First names in the model: {names[:5]}")

    if strategy == "full":
        for p in model.parameters():
            p.requires_grad = True
        return model

    if strategy == "frozen":
        for n, p in model.named_parameters():
            p.requires_grad = _matches(n, head_prefixes) or (
                train_backbone_norms and _matches(n, backbone_prefixes) and "norm" in n)
        return model

    # strategy == "lora"
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as e:  # pragma: no cover
        raise ImportError("The 'lora' recipe needs PEFT: pip install peft") from e
    if not lora_targets:
        raise ValueError("Pass lora_targets: the names of the Linear layers inside the backbone "
                         "to adapt, e.g. ['q_proj', 'k_proj', 'v_proj', 'o_proj'].")

    # Only adapt Linear layers that live inside the backbone, never the head.
    target_modules = [
        n for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and _matches(n + ".", backbone_prefixes)
        and n.split(".")[-1] in set(lora_targets)
    ]
    if not target_modules:
        raise ValueError(f"No Linear layers named {list(lora_targets)} found under {tuple(backbone_prefixes)}.")

    # The head is listed in modules_to_save, so PEFT keeps it fully trainable.
    head_modules = sorted({n.rstrip(".") for n in head_prefixes})
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha or 2 * lora_rank,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        modules_to_save=head_modules,
        bias="none",
    )
    return get_peft_model(model, config)


def describe(model: nn.Module) -> str:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"trainable {trainable:,} / {total:,} parameters ({100 * trainable / total:.1f}%)"
