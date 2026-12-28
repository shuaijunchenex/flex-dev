"""Update-rule control for the public SplitFed-V1 HAM10000 example."""
from __future__ import annotations

import torch


class AuthorRear:
    """Train separate rear copies sequentially, starting from one round snapshot."""

    mode = "author_average"
    steps_optimizer_per_batch = True

    def __init__(self, model, optimizer, aggregator):
        if not isinstance(optimizer, torch.optim.Adam) or isinstance(optimizer, torch.optim.AdamW):
            raise ValueError("The author update control requires an Adam rear optimizer")
        self.model = model
        self.optimizer = optimizer
        self.aggregator = aggregator

    def _snapshot(self):
        return {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}

    def begin_round(self):
        self.start = self._snapshot()
        self.updates = []

    def activate(self, client_id):
        self.model.load_state_dict(self.start)
        self.examples = 0

    def backward(self, cut, loss, batch_size, *, scaler=None):
        # Reset Adam's moments and step counters, keeping FL's parameter groups.
        self.optimizer.state.clear()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = cut.grad.detach() if cut.requires_grad else None
        if scaler is None:
            self.optimizer.step()
        else:
            scaler.step(self.optimizer)
        self.examples += batch_size
        return grad

    def finish_visit(self, client_id, shard_size):
        if not self.examples or shard_size <= 0:
            raise ValueError(f"Empty author control visit: {client_id}")
        self.updates.append({"updated_weights": self._snapshot(),
                             "train_record": {"data_sample_num": shard_size}})

    def commit_round(self):
        self.model.load_state_dict(self.aggregator.aggregate(self.updates))
        self.updates.clear()
