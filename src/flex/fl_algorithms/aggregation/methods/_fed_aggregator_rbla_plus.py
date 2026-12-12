from __future__ import annotations

import copy

from ..fed_aggregator_args import FedAggregatorArgs
from ._fed_aggregator_rbla import FedAggregator_RBLA


class FedAggregator_RBLAPlus(FedAggregator_RBLA):
    """RBLA aggregation followed by canonicalized rank-prefix broadcasting.

    RBLA+ always enables canonicalization. The base RBLA method retains its
    independent, optional canonicalization switch.
    """

    def __init__(self, args: FedAggregatorArgs | None = None):
        config = copy.deepcopy(args.key_value_dict.data) if args is not None else {}
        canonicalization = dict(config.get("canonicalization") or {})
        # Scheduling and numerical options remain configurable.
        canonicalization["enabled"] = True
        # Preserve the configured LoRA tensor shapes when a layer's requested
        # rank exceeds its intrinsic matrix rank. Users can explicitly switch
        # this back to "error" for strict validation.
        canonicalization.setdefault("overcomplete_policy", "zero_pad")
        config["canonicalization"] = canonicalization

        super().__init__(FedAggregatorArgs(config))
        self._aggregation_method = "rbla_plus"

    @staticmethod
    def broadcast_lora_state_dict(
        global_sd: dict,
        local_sd: dict,
        lora_suffixes: set[str] = {"lora_A", "lora_B"},
    ) -> dict:
        """Broadcast the leading canonical factors for a client's local rank."""
        return FedAggregator_RBLA.broadcast_lora_state_dict(
            global_sd,
            local_sd,
            lora_suffixes,
        )
