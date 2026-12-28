from __future__ import annotations

from ._vision_split_client import VisionSplitClientStrategy


class VisionSplitLocalClientStrategy(VisionSplitClientStrategy):
    """Train the front locally and upload the detached, pre-update feature batch."""

    sync_contents = "front_and_aux"

    @property
    def needs_cut_grad(self):
        return False

    def sync_state(self, model):
        state = super().sync_state(model)
        # The server has no auxiliary model. Seed its first broadcast from the
        # common client initialization, then aggregate both parts every round.
        state.update(self._obj.node_var.model.aux.state_dict(prefix="aux."))
        return state

    def prepare_upload(self, inputs, labels):
        trainer = self._obj.node_var.trainer
        return trainer.local_step(inputs, labels, amp_dtype=self.amp_dtype, scaler=self.scaler)
