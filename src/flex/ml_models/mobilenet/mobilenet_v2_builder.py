"""Shared MobileNetV2 construction for complete models and independently trained parts."""
from __future__ import annotations

import torch
from torch import nn


class MobileNetV2Builder:
    @staticmethod
    def backbone(pretrained: bool, weights: str) -> nn.Module:
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        return mobilenet_v2(weights=MobileNet_V2_Weights[weights] if pretrained else None)

    @staticmethod
    def classifier(in_features: int, num_classes: int, seed=None, *, seed_all_devices=False) -> nn.Linear:
        """Seed just the new classifier, preserving the dense model's original seed policy."""
        with torch.random.fork_rng(devices=[], enabled=seed is not None):
            if seed is not None:
                if seed_all_devices:
                    torch.manual_seed(int(seed))
                else:
                    torch.random.default_generator.manual_seed(int(seed))
            return nn.Linear(in_features, num_classes)

    @staticmethod
    def adapt_layer(layer: nn.Module, index: int, rank: int, alpha: float, seed: int) -> None:
        """Use the original feature index in LoRA seeds, independent of the model cut."""
        from ..lora.convolution_adapter import adapt_convolution

        layer.requires_grad_(False)
        for name, conv in list(layer.named_modules()):
            if not isinstance(conv, nn.Conv2d) or conv.kernel_size != (1, 1) or conv.groups != 1:
                continue
            parent, _, child = name.rpartition(".")
            adapted = adapt_convolution(conv, f"{index}.{name}", rank, alpha, rank, alpha / rank, seed)
            setattr(layer.get_submodule(parent), child, adapted)
