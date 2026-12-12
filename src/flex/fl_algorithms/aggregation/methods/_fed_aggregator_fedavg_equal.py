from ..fed_aggregator_args import FedAggregatorArgs
from ._fed_aggregator_fedavg import FedAggregator_FedAvg


class FedAggregator_FedAvgEqual(FedAggregator_FedAvg):
    """Average client states with equal votes as in the SplitFed-V1 author code."""

    def __init__(self, args: FedAggregatorArgs | None = None):
        super().__init__(args)
        self._aggregation_method = "fedavg_equal"

    def _do_aggregation(self) -> None:
        if not self._aggregation_data_dict:
            raise ValueError("Equal client averaging requires at least one update")
        reference = self._aggregation_data_dict[0][0]
        # FedAvg rounds integer counters. The reference divides them in floating
        # point, then truncates when loading the result into the original model.
        self._aggregation_data_dict = [
            ({k: v if v.is_floating_point() else v.float() for k, v in state.items()}, 1)
            for state, _ in self._aggregation_data_dict
        ]
        super()._do_aggregation()
        for key, value in reference.items():
            if not value.is_floating_point():
                self._aggregated_weight[key] = self._aggregated_weight[key].to(dtype=value.dtype)
