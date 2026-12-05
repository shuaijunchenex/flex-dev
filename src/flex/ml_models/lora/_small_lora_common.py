"""Shared building blocks for the small LoRA models (MNIST MLP / ViT)."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from ...ml_algorithms.lora import MSLoRALinear
from ..nn_model_args import NNModelArgs

LORA_SUFFIXES = (".lora_A", ".lora_B")


def effective_rank(args: NNModelArgs, in_features: int, out_features: int) -> int:
    """Client rank = round(lora_r * rank_ratio), at least 1 and at most min(in, out)."""
    base_rank = int(args.get("lora_r|lora_rank", 16))
    ratio = float(args.get("rank_ratio", 1))
    if base_rank < 1 or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("lora_r and rank_ratio must be positive.")
    return min(max(1, round(base_rank * ratio)), in_features, out_features)


def make_linear(args: NNModelArgs, in_features: int, out_features: int, use_lora: bool) -> nn.Linear:
    if not use_lora:
        return nn.Linear(in_features, out_features)
    # alpha is fixed by lora_r (not by the client's rank), like the other LoRA models.
    alpha = float(args.get("lora_alpha", 2.0 * int(args.get("lora_r|lora_rank", 16))))
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("lora_alpha must be positive and finite.")
    return MSLoRALinear(
        in_features, out_features,
        r=effective_rank(args, in_features, out_features),
        lora_alpha=alpha,
        lora_dropout=float(args.get("lora_dropout", 0.0)),
        merge_weights=False,
    )


def load_base_checkpoint(model: nn.Module, args: NNModelArgs) -> None:
    """Load a pretrained base (e.g. a centrally trained full model) into a LoRA or full model."""
    path = args.get("checkpoint_path")
    if not path:
        return
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not bool(args.get("checkpoint_load_head", True)):
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith(LORA_SUFFIXES)
               and (bool(args.get("checkpoint_load_head", True)) or not k.startswith("head."))]
    if missing or unexpected:
        raise ValueError(f"Checkpoint {path} does not match the model: missing={missing}, unexpected={unexpected}")


def freeze_for_lora(model: nn.Module, args: NNModelArgs, head_prefix: str = "head.") -> None:
    """Train LoRA factors and the dense head; optionally the biases of LoRA layers."""
    train_head = bool(args.get("train_head", True))
    train_bias = bool(args.get("train_bias", False))
    lora_layers = {name for name, m in model.named_modules() if isinstance(m, MSLoRALinear)}
    for name, param in model.named_parameters():
        owner, _, leaf = name.rpartition(".")
        is_factor = name.endswith(LORA_SUFFIXES)
        is_head = train_head and name.startswith(head_prefix) and owner not in lora_layers
        is_bias = train_bias and leaf == "bias" and owner in lora_layers
        param.requires_grad_(is_factor or is_head or is_bias)


def lora_config(model: nn.Module) -> dict:
    return {
        "suffix_A": "lora_A",
        "suffix_B": "lora_B",
        "sp_suffix": "sp_aggregated",
        "has_non_lora_params": any(
            p.requires_grad and not name.endswith(LORA_SUFFIXES) for name, p in model.named_parameters()
        ),
    }
