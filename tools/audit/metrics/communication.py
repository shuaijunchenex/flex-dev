"""Sum training events once, keeping validation and test outside the budget."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict

from ..schema import Run


class Ledger:
    def __init__(self, run: Run):
        self.run = run
        self.events = defaultdict(list)
        for event in run.traffic:
            self.events[event.epoch].append(event)
        self.once = run.progress_unit == "server_epoch"
        expected = {0} if self.once else set(range(1, len(run.records) + 1))
        clients = sorted(run.info["train_counts"])
        if set(self.events) != expected or any(
                sorted(e.client for e in events) != clients for events in self.events.values()):
            raise ValueError("Expected exactly one traffic record per client and communication event")
        self.client_totals = dict.fromkeys(clients, 0)
        self.up = self.down = 0

    def advance(self, epoch: int, prediction) -> tuple[dict, list[dict]]:
        events = self.events.get(0 if self.once and epoch == 1 else epoch, [])
        details = []
        for event in events:
            self.client_totals[event.client] += event.total
            details.append(dict(**asdict(event), train_samples=self.run.info["train_counts"][event.client],
                                up=event.up, down=event.down, total=event.total,
                                client_cumulative_bytes=self.client_totals[event.client]))
        up, down = sum(e.up for e in events), sum(e.down for e in events)
        self.up += up
        self.down += down
        total = self.up + self.down
        stats = dict(up_bytes=up, down_bytes=down, cumulative_up_bytes=self.up, cumulative_down_bytes=self.down,
                     cumulative_bytes=total, kib_per_sample=total / self.run.n_train / 1024,
                     mean_client_bytes=total / self.run.clients, max_client_bytes=max(self.client_totals.values()))
        if prediction is not None:
            expected_up = prediction.up_bytes if events else 0
            expected_down = prediction.down_bytes if events else 0
            stats.update(predicted_up_bytes=expected_up, predicted_down_bytes=expected_down,
                         up_error_bytes=up - expected_up, down_error_bytes=down - expected_down)
        return stats, details
