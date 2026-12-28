"""FFA-LoRA server: FedAvg server whose aggregation keeps the shared LoRA A factors (Sun et al., ICLR 2024)."""
from __future__ import annotations

from ._fedavg_server import FedAvgServerStrategy


class FfaLoraServerStrategy(FedAvgServerStrategy):
    """
    FedAvg server for ``ffa_lora`` clients. The aggregation section must use ``method: ffalora``
    (yamls/aggregation/aggregation_ffalora.yaml): it keeps the shared A and averages B and the other entries.
    """

    def __init__(self, args, server_node) -> None:
        super().__init__(args, server_node)
        self._strategy_type = "ffa_lora"

    def _create_inner(self, args, server_node) -> None:
        super()._create_inner(args, server_node)
        self._strategy_type = "ffa_lora"
        return self

    # override
    def aggregation(self) -> dict:
        method = self._obj.node_var.aggregation_method.aggregated_method
        if method != "ffalora":
            raise ValueError(f"ffa_lora needs the ffalora aggregation (aggregation_ffalora.yaml), got {method}")
        return super().aggregation()
