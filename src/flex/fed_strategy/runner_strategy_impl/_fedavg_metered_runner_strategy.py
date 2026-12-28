from __future__ import annotations

from functools import partial
from typing import Callable

from ...ml_utils.communication import ByteMeter, TensorWire, state_bytes
from ...ml_utils.model_utils import ModelUtils
from ._fedavg_runner_strategy import FedAvgRunnerStrategy


class FedAvgMeteredRunnerStrategy(FedAvgRunnerStrategy):
    """
    FedAvg rounds with configurable per-client communication metering.

    In every round each participant downloads the global model (the broadcast before the round) and
    uploads its update. Only the synchronized state is charged: parameters that train and the floating
    buffers of modules that train (a frozen backbone is identical on every client and never travels).
    Dense encoded broadcasts include all buffers, with integer counters at their original width.
    ``bytes_per_value`` defaults to the historical two-byte estimate. Set it to
    ``actual`` to count each tensor by dtype. With ``wire_dtype: fp16``, the
    selected state makes an FP16 round trip before local training and aggregation.
    ``fixed_keys`` names state entries that every client
    keeps fixed and identical although they are parameters (e.g. ``[lora_A]`` with the ``ffa_lora``
    strategies): an entry whose dotted key contains one of these names is not exchanged. ``traffic[r]`` holds ``{client id: {"up", "down"}}``
    of round ``r``; every function in ``round_listeners`` is called as ``listener(round, traffic, self)``
    after the round's evaluation.
    """

    def __init__(self, runner, args, client_node, server_node) -> None:
        super().__init__(runner, args, client_node, server_node)
        self._strategy_type = "fedavg_metered"
        options = args.key_value_dict.data
        self.wire = TensorWire(options.get("wire_dtype"))
        self.bytes_per_value = options.get("bytes_per_value", "actual" if self.wire.dtype is not None else 2)
        if self.wire.dtype is not None and self.bytes_per_value != "actual":
            raise ValueError("wire_dtype requires bytes_per_value: actual")
        self.byte_meter = ByteMeter()
        self.fixed_keys = tuple(options.get("fixed_keys") or ())
        self.traffic: list[dict] = []
        self.round_listeners: list[Callable] = []
        self._sync_keys: list[str] | None = None

    @staticmethod
    def synchronized_keys(model, fixed_keys=(), *, include_dense_buffers=False) -> list[str]:
        """Dense FedAvg aggregates the entire state, including BatchNorm counters."""
        if include_dense_buffers and not fixed_keys and all(p.requires_grad for p in model.parameters()):
            return list(ModelUtils.unwrap_model(model).state_dict())
        return ModelUtils.synchronized_state_keys(model, fixed_keys)

    @property
    def sync_keys(self) -> list[str]:
        if self._sync_keys is None:
            self._sync_keys = self.synchronized_keys(self.server_node.node_var.model, self.fixed_keys,
                                                     include_dense_buffers=self.wire.dtype is not None)
        return self._sync_keys

    def payload_bytes(self, state: dict) -> int:
        if self.wire.dtype is not None:
            return self.wire.state_bytes(state, self.sync_keys)
        return state_bytes(state, self.sync_keys, bytes_per_value=self.bytes_per_value)

    def get_downlink_decoder(self):
        if self.wire.dtype is not None:
            return partial(self.wire.roundtrip_state, keys=tuple(self.sync_keys))

    def simulate_client_local_training_process(self, participants):
        if self.wire.dtype is None:
            yield from super().simulate_client_local_training_process(participants)
            return

        # FedAvg broadcasts a shared state by reference. Decode only the
        # participants' copies without rounding the server's master weights.
        resources = getattr(self, "_resource_manager", None)
        ring = resources.prefetch_ring if resources else None
        for client in participants:
            local = client.node_var
            local.model_weight = (ring.get_weights(client.node_id) if ring else
                                  self.wire.roundtrip_state(local.model_weight, self.sync_keys))
            for update in super().simulate_client_local_training_process([client]):
                received = self.wire.roundtrip_state(update["updated_weights"], self.sync_keys)
                update["updated_weights"] = received
                # The FedAvg training record also references this update.
                if "updated_weights" in update["train_record"]:
                    update["train_record"]["updated_weights"] = received
                yield update

    # override
    def _on_round_end(self, round_index: int, participants: list, client_updates: list) -> None:
        down = self.payload_bytes(ModelUtils.unwrap_model(self.server_node.node_var.model).state_dict())
        traffic = {}
        for client, update in zip(participants, client_updates):
            traffic[str(client.node_id)] = self.byte_meter.record_round(
                client.node_id, round_index + 1,
                up={"sync": self.payload_bytes(update["updated_weights"])}, down={"sync": down})
        self.traffic.append(traffic)
        for listener in self.round_listeners:
            listener(round_index, traffic, self)
        return
