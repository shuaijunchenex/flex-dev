"""One synchronous split minibatch. The return message reuses this batch's positions."""
from __future__ import annotations

from flex.ml_models.split.text_cut_payload import TextCutPayload
from flex.ml_utils.communication import tensor_bytes
from ..compression import AbstractCutCompressor, CutPayload


class CutExchange:
    """Account for the two directions where the trainer hands off detached tensors."""

    def __init__(self, counts: dict, compressor: AbstractCutCompressor | None = None):
        self.counts = counts
        self.compressor = compressor
        self.payload: CutPayload | None = None

    def uplink(self, activation, labels):
        if self.payload is not None:
            raise RuntimeError("The previous cut gradient is still pending")
        self.counts["label_up"] += tensor_bytes(labels)
        if self.compressor is None:
            tensors = activation
            if isinstance(activation, TextCutPayload):
                tensors = (activation.hidden_states, activation.attention_mask)
            self.counts["activation_up"] += tensor_bytes(tensors)
            return activation

        received, payload = self.compressor.compress(activation, labels)
        self.payload = payload
        self.counts["activation_up"] += int(payload.up_bytes.sum()) + payload.up_meta
        # Index bytes are part of activation_up. Keep the breakdown outside the additive ledger.
        if "index_bytes" in payload.extra:
            self.counts["index_up"] = self.counts.get("index_up", 0) + payload.extra["index_bytes"]
        return received

    def downlink(self, gradient):
        if self.compressor is None:
            self.counts["cut_grad_down"] += tensor_bytes(gradient)
            return gradient
        payload, self.payload = self.payload, None
        if payload is None:
            raise RuntimeError("Each compressed gradient requires its own activation payload")
        received = self.compressor.compress_grad(gradient, payload)
        if payload.down_bytes is None:
            raise RuntimeError("The cut compressor did not report its gradient bytes")
        self.counts["cut_grad_down"] += int(payload.down_bytes.sum()) + payload.down_meta
        return received
