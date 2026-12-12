from __future__ import annotations

import torch
from torch import nn


class AuxiliaryHead(nn.Module):
    """
    " Classifier on the cut activation that gives a client its local loss (local-loss split learning): global
    " average pooling of a feature map, then a linear layer, or a hidden layer of ``hidden`` units first
    """

    def __init__(self, channels: int, num_classes: int, hidden: int = 0):
        super().__init__()
        layers = [nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, num_classes)] if hidden \
            else [nn.Linear(channels, num_classes)]
        self.net = nn.Sequential(*layers)
        return

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.mean((2, 3)) if z.dim() == 4 else z)

    @staticmethod
    def values(channels: int, num_classes: int, hidden: int = 0) -> int:
        """
        " Parameter count, e.g. for its synchronization bytes
        """
        if hidden:
            return (channels + 1) * hidden + (hidden + 1) * num_classes
        return (channels + 1) * num_classes
