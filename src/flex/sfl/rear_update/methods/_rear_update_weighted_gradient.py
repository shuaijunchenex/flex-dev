"""SplitFed-V1, with an explicit interpretation of the multi-batch round."""

from __future__ import annotations

import torch


class WeightedGradientRear:
    """One shared parameter snapshot and one optimizer step per round.

    The client backpropagates its ordinary mean-loss gradient immediately. Only the
    server gradients are sample weighted. Every visit starts from the same BN buffers.
    """

    mode = "weighted_gradient"
    steps_optimizer_per_batch = False  # commit_round owns the single optimizer step

    def __init__(self, model, optimizer, aggregator, *, aggregate_buffers=True):
        self.model = model
        self.optimizer = optimizer
        self.aggregator = aggregator
        self.aggregate_buffers = aggregate_buffers

    def begin_round(self):
        self.total = 0
        self._gradient_sums = {}
        self.step_skipped = False
        self.buffer_updates = []
        # Even averaging identical frozen buffers can introduce FP32 rounding drift.
        self.buffers = ({name: value.detach().clone() for name, value in self.model.named_buffers()}
                        if self.aggregate_buffers else {})
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _restore(self, state):
        for name, value in self.model.named_buffers():
            value.copy_(state[name])

    def activate(self, client_id):
        if self.buffers:
            self._restore(self.buffers)
        self.examples = 0

    def backward(self, cut, loss, batch_size, *, scaler=None):
        self.examples += batch_size
        if scaler is not None:
            # The front steps every batch, so the loss scale may change even
            # within a visit. Only unscaled FP32 parameter gradients may be
            # added across batches. Keep the cut at this batch's loss scale.
            loss.backward()
            scaler.unscale_(self.optimizer)
            for param in self.model.parameters():
                if param.grad is None:
                    continue
                if param not in self._gradient_sums:
                    self._gradient_sums[param] = param.grad.mul_(batch_size)
                else:
                    self._gradient_sums[param].add_(param.grad, alpha=batch_size)
            self.optimizer.zero_grad(set_to_none=True)
            return cut.grad.detach() if cut.requires_grad else None
        # Accumulate sums in the rear's FP32 .grad fields. The activation belongs
        # to this batch only, so undo the weighting before sending its gradient.
        (loss * batch_size).backward()
        return cut.grad.detach().div_(batch_size) if cut.requires_grad else None

    def finish_visit(self, client_id, shard_size):
        if self.examples == 0 or shard_size <= 0:
            raise ValueError(f"Empty V1 client visit: {client_id}")
        self.total += self.examples
        if self.buffers:
            snapshot = {k: v.detach().to("cpu", copy=True) for k, v in self.model.named_buffers()}
            self.buffer_updates.append({"updated_weights": snapshot, "train_record": {"data_sample_num": shard_size}})

    @torch.no_grad()
    def commit_round(self):
        if not self.total:
            raise ValueError("V1 cannot update the rear without training samples")
        if self._gradient_sums:
            # A single non-finite contribution invalidates this optimizer step.
            # The shared scaler has already seen the overflow at unscale_ time.
            finite = torch.stack([grad.isfinite().all() for grad in self._gradient_sums.values()])
            self.step_skipped = not bool(finite.all())
            for param, grad in self._gradient_sums.items():
                param.grad = grad
            self._gradient_sums.clear()
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.div_(self.total)
        if not self.step_skipped:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.buffer_updates:
            self._restore(self.aggregator.aggregate(self.buffer_updates))
