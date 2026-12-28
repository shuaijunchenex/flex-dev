"""Matched ResNet-18 backbones for federated LoRA and the layer2 split."""
from __future__ import annotations

import math

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.resnet import BasicBlock, ResNet

from ..lora.convolution_adapter import adapt_convolution
from ..nn_model import NNModel
from ..nn_model_args import NNModelArgs


def _backbone(args):
    """Initialize the backbone and head independently of the training RNG and LoRA construction."""
    seed = int(args.get("initialization_seed", 42))
    weights = ResNet18_Weights[args.get("weights", "IMAGENET1K_V1")] if args.get("pretrained", True) else None
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(args.get("backbone_seed", seed)))
        model = resnet18(weights=weights)
        torch.random.default_generator.manual_seed(seed)
        model.fc = nn.Linear(model.fc.in_features, int(args.num_classes))
    return model


class NNModel_ResNet18LoRA(NNModel):
    """Adapt the 16 residual 3x3 convolutions. The stem, projections and BN stay frozen."""

    resource_cache_layers = (ResNet, BasicBlock)

    def create_model(self, args: NNModelArgs):
        super().create_model(args)
        rank = round(int(args.get("lora_rank_conv", 8)) * float(args.get("rank_ratio", 1.0)))
        alpha = float(args.get("lora_alpha_conv", rank))
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("ResNet-18 requires positive LoRA rank and alpha")
        seed = int(args.get("initialization_seed", 42))
        self.model = _backbone(args).requires_grad_(False)
        self.model.fc.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            for name, layer in list(self.model.named_modules()):
                if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3):
                    parent, _, child = name.rpartition(".")
                    adapter = adapt_convolution(layer, name, rank, alpha, rank, alpha / rank, seed)
                    setattr(self.model.get_submodule(parent), child, adapter)
        self._lora_config = dict(suffix_A="lora_A", suffix_B="lora_B", sp_suffix="sp_aggregated",
                                 has_non_lora_params=True)
        return self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, "model"):
            for module in self.model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, x):
        return self.model(x)


class NNModel_SplitResNet18(NNModel):
    """E2 ends at layer2. A 224x224 image yields a 128x28x28 cut tensor."""

    resource_cache_layers = (BasicBlock,)
    front_lora_rank = rear_lora_rank = 0

    def create_model(self, args: NNModelArgs):
        super().create_model(args)
        self.part = args.get("part", "full")
        self.cut_entry = args.get("cut_entry", "E2")
        if self.part not in ("front", "full") or self.cut_entry != "E2" or args.get("split_cut", "E2") != "E2":
            raise ValueError("Use a ResNet-18 front or full model at E2")
        if not args.get("front_trainable", True) or args.get("front_lora_rank") or args.get("rear_lora_rank"):
            raise ValueError("The ResNet-18 split uses dense trainable layers")
        model = _backbone(args)
        self.front = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1, model.layer2)
        if self.part == "full":
            self.rear = nn.Sequential(model.layer3, model.layer4, model.avgpool, nn.Flatten(1))
            self.head = model.fc
        return self

    def forward_front(self, x):
        return self.front(x)

    def forward_rear(self, z):
        return self.head(self.rear(z))

    def forward(self, x):
        z = self.forward_front(x)
        return z if self.part == "front" else self.forward_rear(z)

    def split(self, cut=None):
        if self.part != "full" or cut not in (None, self.cut_entry):
            raise ValueError("ResNet-18 split requires the full model at E2")
        return self.front, nn.Sequential(self.rear, self.head)
