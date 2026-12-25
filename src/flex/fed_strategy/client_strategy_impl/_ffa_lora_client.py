"""FFA-LoRA local training: FedAvg with the LoRA A factors frozen (Sun et al., ICLR 2024)."""
from __future__ import annotations

from functools import partial
from typing import Any, Tuple

import torch.nn as nn

from ._fedavg_client import FedAvgClientTrainingStrategy


def is_lora_a_key(key: str) -> bool:
    return "lora_A" in key.split(".")


class FfaLoraClientTrainingStrategy(FedAvgClientTrainingStrategy):
    """
    FedAvg local training in which every ``lora_A`` stays at the received (shared) value and only B and the
    remaining trainable parameters (e.g. the classifier) train. Pair with the ``ffa_lora`` server strategy and
    the ``ffalora`` aggregation, which keeps the shared A and averages B. A changed A raises an error.
    """

    def __init__(self, args, client_node):
        super().__init__(args, client_node)
        self._strategy_type = "ffa_lora"

    def _create_inner(self, args, client_node) -> None:
        super()._create_inner(args, client_node)
        self._strategy_type = "ffa_lora"

    # override
    def _prepare_training_model(self, model: nn.Module) -> None:
        for key, parameter in model.named_parameters():
            if is_lora_a_key(key):
                parameter.requires_grad_(False)
        return

    # override
    def local_training_step(self) -> Tuple[dict, Any]:
        anchors = {key: value.detach().cpu().clone()
                   for key, value in self._obj.node_var.model_weight.items() if is_lora_a_key(key)}
        if not anchors:
            raise ValueError("ffa_lora needs a model with LoRA A factors (lora_A)")
        resources = getattr(self, "_resource_manager", None)
        if resources is not None:
            return resources.train(self, validate=partial(self._check_anchors, anchors))

        updated_weights, train_record = super().local_training_step()
        self._check_anchors(anchors, updated_weights)
        return updated_weights, train_record

    @staticmethod
    def _check_anchors(anchors, updated_weights):
        change = max(float((updated_weights[key].detach().cpu() - anchor).abs().max())
                     for key, anchor in anchors.items())
        if change != 0.0:
            raise RuntimeError(f"FFA-LoRA invariant violated: max |A_after - A_before| = {change}")
