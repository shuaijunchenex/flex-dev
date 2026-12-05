"""ImageNet MobileNetV2 cut at one of five bottleneck entries.

``layers`` are ``features[0..18]`` followed by global pooling (index 19). A client using entry
``e`` runs ``layers[0..e]``; the server runs ``layers[e+1..19]`` and a new classification head.
The entries and the pretrained weights match ``test/sfl/rate_entry/model.py``.
"""
from __future__ import annotations

import torch
from torch import nn

from flex.ml_models.nn_model import NNModel
from flex.ml_models.nn_model_args import NNModelArgs


class _GlobalPool(nn.Module):
    def forward(self, x):
        return x.mean((2, 3))


class NNModel_SplitMobileNetV2(NNModel):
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
        cut = self.ENTRIES[self.cut_entry]

        layers = self.backbone_layers(bool(args.get("pretrained", True)), args.get("weights", "IMAGENET1K_V2"))
        if self.part in ("front", "full"):
            self.front = nn.Sequential(*layers[: cut + 1])
            self.front.requires_grad_(self.front_trainable)
        if self.part in ("rear", "full"):
            self.rear = nn.Sequential(*layers[cut + 1:])
            self.head = nn.Sequential(nn.Dropout(float(args.get("dropout", 0.2))),
                                      nn.Linear(self.EMBED, int(args.get("num_classes", 10))))
        return self.train(self.training)

    @staticmethod
    def backbone_layers(pretrained: bool = True, weights: str = "IMAGENET1K_V2") -> list[nn.Module]:
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        model = mobilenet_v2(weights=MobileNet_V2_Weights[weights] if pretrained else None)
        return list(model.features) + [_GlobalPool()]

    def train(self, mode: bool = True):
        super().train(mode)
        # A frozen front keeps its pretrained BatchNorm statistics.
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
