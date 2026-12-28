from __future__ import annotations

import torch
from torch import nn

from flex.ml_utils.model_utils import ModelUtils
from flex.ml_utils.training_utils import TrainingUtils
from flex.sfl.compression import CutCompressorFactory
from flex.sfl.protocol.front_sync import FrontSynchronizer
from flex.sfl.rear_update import RearUpdateFactory
from ._split_server import SplitServerStrategy


class _CutEvaluationModel(nn.Module):
    """Run the shared evaluation loop on the synchronized model with its inference cut."""

    def __init__(self, full_model, compressor, amp_dtype=None):
        super().__init__()
        self.full_model = full_model
        self.compressor = compressor
        self.amp_dtype = amp_dtype

    def forward(self, inputs):
        # Override the classifier's outer autocast for FP32 controls and FP16 runs.
        with torch.autocast(device_type=inputs.device.type, enabled=self.amp_dtype is not None,
                            dtype=self.amp_dtype):
            activation = self.full_model.forward_front(inputs)
            received, _ = self.compressor.compress_eval(activation)
            # The evaluator reduces cross entropy outside this autocast scope.
            return self.full_model.forward_rear(received).float()


class VisionSplitServerStrategy(SplitServerStrategy):
    """Evaluate the synchronized front and the currently committed rear together."""

    def __init__(self, args, server_node):
        super().__init__(args, server_node)
        var = server_node.node_var
        var.strategy = self
        var.cut_compressor = CutCompressorFactory.create_for_node(var.config_dict, server_node.node_id)
        self.amp_dtype = None
        self.scaler = None

    def configure_amp(self, dtype):
        self.amp_dtype = dtype
        self.scaler = TrainingUtils.make_scaler(self._obj.node_var.device, dtype is not None, dtype)

    def initialize(self, clients, protocol):
        self._prepare_rear()
        var = self._obj.node_var
        self.use_amp = protocol["use_amp"]
        # The client policy controls the wire subset; the server supplies the global front.
        client = clients[0].strategy
        state = client.sync_state(var.full_model)
        ModelUtils.validate_state_dict(state, client.sync_state(clients[0].node_var.model), context="Initial front")
        initial = {key: value.detach().clone() for key, value in state.items()}
        self.front_sync = FrontSynchronizer(clients, protocol["front_sync"], aggregator=var.aggregation_method,
                                            initial_front=initial,
                                            wire_dtype=protocol.get("wire_dtype") if len(clients) > 1 else None)
        self.rear_state = RearUpdateFactory.create(
            protocol["rear_mode"], var.model, var.optimizer, var.aggregation_method,
            aggregate_buffers=not var.full_model.rear_lora_rank)
        if var.cut_compressor is not None:
            # Keep inference identical across the paired AMP and FP32 training runs.
            evaluation_dtype = self.amp_dtype
            if protocol.get("compute_dtype") == "fp32":
                evaluation_dtype = TrainingUtils.resolve_amp_dtype(var.device, var.model_evaluator.amp_dtype)
            var.model_evaluator.change_model(_CutEvaluationModel(var.full_model, var.cut_compressor, evaluation_dtype))

    def _evaluation_front(self):
        # An auxiliary classifier is synchronized for the next round but has no inference role.
        return {k: v for k, v in self.front_sync.factors.items() if not k.startswith("aux.")}

    def evaluate(self):
        super().evaluate()
        # Evaluation parks the full model on CPU. Refresh the shared rear's views
        # so the node cannot retain the old CUDA storage across rounds.
        var = self._obj.node_var
        var.model_weight = var.model.state_dict()

    def step(self, activation, labels, *, need_cut_grad):
        with TrainingUtils.make_autocast(self._obj.node_var.device, self.use_amp, self.amp_dtype):
            cut, loss, stats = self.forward(activation, labels, need_cut_grad=need_cut_grad)
        scaled = self.scaler.scale(loss) if self.scaler is not None else loss
        if self.rear_state.mode != "shared":
            grad = self.rear_state.backward(cut, scaled, stats["n_examples"], scaler=self.scaler)
        elif self.scaler is not None:
            grad = self._obj.node_var.trainer.backward(cut, scaled, scaler=self.scaler)
        else:
            grad = self.backward(cut, loss)
        return grad, loss.item(), stats
