"""ImageNet MobileNetV2 cut at one of five bottleneck entries.

``layers`` are ``features[0..18]`` followed by global pooling (index 19). A client using entry
``e`` runs ``layers[0..e]``; the server runs ``layers[e+1..19]`` and a new classification head.
The entries and the pretrained weights match ``test/sfl/rate_entry/model.py``.

With ``front_lora_rank`` / ``rear_lora_rank`` > 0 the pointwise convolutions of that side get LoRA factors
(SplitLoRA, Lin et al., 2024): its pretrained weights and BatchNorm statistics stay frozen and only the factors
train. The factors are those of ``mobilenet_v2_lora`` (same layer names, ``lora_alpha`` and ``lora_seed``), so
both sides together train exactly the federated LoRA model's parameters (the head trains fully).

An explicit ``backbone_seed`` gives separately constructed nodes the same initial backbone.
On a client (``part: front``), ``aux_hidden`` adds a local classifier without changing the
cut activation returned by forward(). Zero selects a single linear layer after pooling.
"""
from __future__ import annotations

import torch
from torch import nn

from ..mobilenet.mobilenet_v2_builder import MobileNetV2Builder
from ..nn_model import NNModel
from ..nn_model_args import NNModelArgs
from .auxiliary_head import AuxiliaryHead


class _GlobalPool(nn.Module):
    def forward(self, x):
        return x.mean((2, 3))


class _LoRAFeatures(nn.Sequential):
    """Keep BN frozen when a split trainer switches its own subtree to training."""

    def train(self, mode: bool = True):
        # eval mode preserves gradients for the unmerged A/B factors.
        return super().train(False)


class NNModel_SplitMobileNetV2(NNModel):
    resource_cache_layers = MobileNetV2Builder.resource_cache_layers + (_GlobalPool, _LoRAFeatures, AuxiliaryHead)
    ENTRIES = {"E1": 3, "E2": 6, "E3": 13, "E4": 16, "E5": 19}
    POOLED = 19
    EMBED = 1280

    def create_model(self, args: NNModelArgs):
        super().create_model(args)
        self.part = args.get("part", "full")
        if self.part not in ("front", "rear", "full"):
            raise ValueError(f"Expected part front/rear/full, got {self.part}")
        self.cut_entry = args.get("cut_entry", "E3")
        if self.cut_entry not in self.ENTRIES:
            raise ValueError(f"Unknown cut_entry {self.cut_entry}; expected one of {list(self.ENTRIES)}")
        self.front_trainable = bool(args.get("front_trainable", False))
        self.front_lora_rank = int(args.get("front_lora_rank", 0))
        self.rear_lora_rank = int(args.get("rear_lora_rank", 0))
        cut = self.ENTRIES[self.cut_entry]

        backbone_seed = args.get("backbone_seed")
        with torch.random.fork_rng(devices=[], enabled=backbone_seed is not None):
            if backbone_seed is not None:
                torch.random.default_generator.manual_seed(int(backbone_seed))
            layers = self.backbone_layers(bool(args.get("pretrained", True)), args.get("weights", "IMAGENET1K_V2"))
        self._add_lora(layers, cut, args)
        if self.part in ("front", "full"):
            front_type = _LoRAFeatures if self.front_lora_rank else nn.Sequential
            self.front = front_type(*layers[: cut + 1])
            # adapt_layer already left only A/B trainable on a LoRA front.
            if not self.front_trainable:
                self.front.requires_grad_(False)
        if self.part == "front" and args.get("aux_hidden") is not None:
            hidden = args.get("aux_hidden")
            if type(hidden) is not int or hidden < 0:
                raise ValueError("aux_hidden must be a nonnegative integer")
            channels = self.EMBED if cut == self.POOLED else layers[cut].out_channels
            seed = args.get("initialization_seed")
            with torch.random.fork_rng(devices=[], enabled=seed is not None):
                if seed is not None:
                    torch.random.default_generator.manual_seed(int(seed))
                self.aux = AuxiliaryHead(channels, int(args.num_classes), hidden)
        if self.part in ("rear", "full"):
            rear_type = _LoRAFeatures if self.rear_lora_rank else nn.Sequential
            self.rear = rear_type(*layers[cut + 1:])
            self.head = nn.Sequential(
                nn.Dropout(float(args.get("dropout", 0.2))),
                MobileNetV2Builder.classifier(
                    self.EMBED, int(args.get("num_classes", 10)), args.get("initialization_seed", None),
                ),
            )
        return self.train(self.training)

    def _add_lora(self, layers: list[nn.Module], cut: int, args: NNModelArgs) -> None:
        """Adapt each side independently while preserving the classifier's RNG stream."""
        if not (self.front_lora_rank or self.rear_lora_rank):
            return
        seed = int(args.get("lora_seed", 42))
        with torch.random.fork_rng(devices=[]):
            for index, layer in enumerate(layers):
                rank = self.front_lora_rank if index <= cut else self.rear_lora_rank
                if rank:
                    alpha = float(args.get("lora_alpha", rank))
                    MobileNetV2Builder.adapt_layer(layer, index, rank, alpha, seed)

    def set_front_trainable(self) -> NNModel_SplitMobileNetV2:
        """
        " Train the front on the device: every front parameter, or only its LoRA factors
        """
        self.front_trainable = True
        if self.front_lora_rank:
            for name, parameter in self.front.named_parameters():
                parameter.requires_grad_(name.endswith(("lora_A", "lora_B")))
        else:
            self.front.requires_grad_(True)
        return self.train(self.training)

    def train_front(self, front: nn.Module | None = None) -> nn.Module:
        """
        " Training mode for the front or a client's copy of it; a LoRA front keeps its BatchNorm statistics
        """
        front = self.front if front is None else front
        return front.eval() if self.front_lora_rank else front.train()

    def train_rear(self) -> nn.Module:
        """
        " Training mode for the rear; a LoRA rear keeps its BatchNorm statistics
        """
        return self.rear.eval() if self.rear_lora_rank else self.rear.train()

    @staticmethod
    def backbone_layers(pretrained: bool = True, weights: str = "IMAGENET1K_V2") -> list[nn.Module]:
        model = MobileNetV2Builder.backbone(pretrained, weights)
        return list(model.features) + [_GlobalPool()]

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self, "front") and not self.front_trainable:
            self.front.eval()
        return self

    def forward_front(self, x: torch.Tensor) -> torch.Tensor:
        return self.front(x)

    def forward_rear(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(self.rear(z))

    def forward(self, x):
        if self.part == "front":
            return self.forward_front(x)
        if self.part == "rear":
            return self.forward_rear(x)
        return self.forward_rear(self.forward_front(x))

    def split(self, cut: str | None = None) -> tuple[nn.Module, nn.Module]:
        """
        " ``(front, rear with head)`` sharing this model's modules (``part`` must be ``full``)
        """
        if self.part != "full" or (cut is not None and cut != self.cut_entry):
            raise ValueError("split() needs a full model at its own cut_entry")
        return self.front, nn.Sequential(self.rear, self.head)

    @staticmethod
    def cut_shape(cut_entry: str, input_size: int = 224) -> tuple[int, ...]:
        """
        " Shape of one sample's cut features at ``cut_entry``
        """
        layers = NNModel_SplitMobileNetV2.backbone_layers(pretrained=False)
        x = torch.zeros(1, 3, input_size, input_size)
        with torch.no_grad():
            for layer in layers[: NNModel_SplitMobileNetV2.ENTRIES[cut_entry] + 1]:
                x = layer.eval()(x)
        return tuple(x.shape[1:])
