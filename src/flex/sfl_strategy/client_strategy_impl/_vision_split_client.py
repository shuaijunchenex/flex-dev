from __future__ import annotations

from flex.ml_utils.model_utils import ModelUtils
from flex.ml_utils.training_utils import TrainingUtils
from flex.sfl.compression import CutCompressorFactory
from ._split_client import SplitClientStrategy


class VisionSplitClientStrategy(SplitClientStrategy):
    """Camera fronts synchronize model state separately from the per-batch cut."""

    sync_contents = "front"
    sync_full_state = True

    def __init__(self, args, client_node):
        super().__init__(args, client_node)
        var = client_node.node_var
        var.strategy = self
        var.cut_compressor = CutCompressorFactory.create_for_node(var.config_dict, client_node.node_id)
        self.use_amp = False
        self.amp_dtype = None
        self.scaler = None
        self.single = False

    def configure(self, *, single: bool, use_amp: bool, amp_dtype=None, scaler=None):
        self.single = single
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.scaler = scaler

    @property
    def preserve_optimizer_state(self):
        # In the one-client SL limit the front stays on its device across epochs.
        return self.single or super().preserve_optimizer_state

    def sync_state(self, model):
        """Select the same named tensors from a client or the server's full model."""
        return model.front.state_dict(prefix="front.")

    def export_front(self):
        state = self.sync_state(self._obj.node_var.model)
        return {name: value.detach().to("cpu", copy=True) for name, value in state.items()}

    def install_front(self, factors, version):
        var = self._obj.node_var
        ModelUtils.validate_state_dict(factors, self.sync_state(var.model), context="Vision front")
        var.model.load_state_dict(factors, strict=self.sync_full_state)
        var.model_weight = var.model.state_dict()
        if not self.preserve_optimizer_state:
            var.persistent_optimizer_state = None
        self.front_version = version

    def forward(self, inputs):
        with TrainingUtils.make_autocast(self._obj.node_var.device, self.use_amp, self.amp_dtype):
            return super().forward(inputs)

    def backward(self, cut_grad):
        if self.scaler is None:
            return super().backward(cut_grad)
        self._obj.node_var.trainer.backward(cut_grad, scaler=self.scaler)
