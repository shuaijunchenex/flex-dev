from __future__ import annotations

import torch
from torch import nn


class GroupConditionalHead(nn.Module):
    """
    One linear classifier per ground-truth group on a shared embedding.

    Used only to estimate per-group Bayes risks in the risk decomposition; deployment never
    knows the group.
    """

    def __init__(self, in_features: int, num_classes: int, num_groups: int, dropout: float = 0.2, hidden: int = 0):
        super().__init__()
        self.num_classes, self.num_groups = num_classes, num_groups
        self.dropout = nn.Dropout(dropout)
        # A shared hidden layer adds capacity for the estimators' capacity check
        self.trunk = nn.Sequential(nn.Linear(in_features, hidden), nn.ReLU(), nn.Dropout(dropout)) if hidden else nn.Identity()
        self.linear = nn.Linear(hidden or in_features, num_classes * num_groups)
        return

    def forward(self, embedding: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        logits = self.linear(self.trunk(self.dropout(embedding))).view(-1, self.num_groups, self.num_classes)
        return logits[torch.arange(len(groups), device=logits.device), groups]


class ClassificationHeadFactory:
    """Choose the model's classifier, a wider replacement, or a group-aware analysis head."""

    @staticmethod
    def create(model: nn.Module, *, kind: str, hidden: int, num_classes: int, num_groups: int, device) -> nn.Module:
        if kind == "group_conditional":
            return GroupConditionalHead(model.EMBED, num_classes, num_groups, hidden=hidden).to(device)
        if kind != "plain":
            raise ValueError(f"Unsupported classifier head: {kind}")
        if hidden:
            model.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.EMBED, hidden), nn.ReLU(),
                                       nn.Dropout(0.2), nn.Linear(hidden, num_classes)).to(device)
        return model.head
