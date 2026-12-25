from __future__ import annotations

from contextlib import ExitStack

import torch

from flex.ml_utils.training_utils import TrainingUtils
from flex.sfl.metrics.round_traffic import VisionRoundTraffic
from ._split_runner import SplitRunnerStrategy


class VisionSplitRunnerStrategy(SplitRunnerStrategy):
    """Run camera clients through the standard split batch and round lifecycle."""

    traffic_policy = VisionRoundTraffic

    def __init__(self, runner, args, client_nodes, server_node):
        super().__init__(runner, args, client_nodes, server_node)
        self.round_listeners = []

    @property
    def amp_dtype(self):
        # The runner is created before FedNodeVars and the device are available.
        if self.args.get("use_amp", False):
            return TrainingUtils.resolve_amp_dtype(self.server_node.node_var.device, self.args.get("amp_dtype"))
        return None

    @property
    def use_amp(self):
        return self.amp_dtype is not None

    @property
    def optimizer_steps(self):
        rear = self.server.rear_state
        active = {node.node_id for node in self.client_nodes if node.strategy.train_front}
        visits = [row for row in self.train_rows if row["client_id"] in active]
        front_steps = dict(planned=sum(row["steps"] for row in visits),
                           completed=sum(row["front_optimizer_steps"] for row in visits),
                           zero_update_clients=sum(row["front_optimizer_steps"] == 0 for row in visits))
        if rear.steps_optimizer_per_batch:
            rear_steps = dict(planned=sum(row["steps"] for row in self.train_rows) if rear.optimizer is not None else 0,
                              completed=sum(row["rear_optimizer_steps"] for row in self.train_rows))
        else:
            # Weighted V1 makes a single decision after all visits.
            rear_steps = dict(planned=1, completed=int(not rear.step_skipped))
        return dict(front=front_steps, rear=rear_steps)

    def _configure_from_yaml(self):
        super()._configure_from_yaml()
        self.seed = int(self.args.get("seed"))
        self.protocol["wire_dtype"] = self.args.get("wire_dtype")
        if self.args.get("compute_dtype") == "fp32":
            self.protocol["compute_dtype"] = "fp32"
        self.protocol["amp_dtype"] = self.args.get("amp_dtype")
        self.protocol["use_amp"] = self.use_amp
        self.protocol["local_epochs"] = int(self.client_nodes[0].node_var.config_dict["training"]["epochs"])
        # Set the one-client optimizer policy before the initial front broadcast.
        server = self.server_node.strategy
        server.configure_amp(self.amp_dtype)
        for node in self.client_nodes:
            node.strategy.configure(single=len(self.client_nodes) == 1, use_amp=self.protocol["use_amp"],
                                    amp_dtype=server.amp_dtype, scaler=server.scaler)

    def _train_batches(self, round_id, node, row):
        if self.server.scaler is None:
            return super()._train_batches(round_id, node, row)
        # GradScaler can skip either optimizer independently. Count actual
        # steps within this visit and detach both hooks before the next one.
        rear = self.server.rear_state
        with ExitStack() as hooks:
            for side, optimizer in (("front", node.node_var.optimizer), ("rear", rear.optimizer)):
                if optimizer is None or (side == "rear" and not rear.steps_optimizer_per_batch):
                    continue
                key = f"{side}_optimizer_steps"
                row[key] = 0

                def record_step(*_, field=key):
                    row[field] += 1

                hooks.enter_context(optimizer.register_step_post_hook(record_step))
            return super()._train_batches(round_id, node, row)

    def _train_batch(self, node, inputs, labels, profiler):
        result = super()._train_batch(node, inputs, labels, profiler)
        # One update after both optimizers, including a locally supervised front.
        if self.server.scaler is not None:
            self.server.scaler.update()
        return result

    def _evaluate_round(self, round_id, client_ids, updates):
        # Iterating the test loader must not consume the next training RNG draw.
        with torch.random.fork_rng(devices=[]):
            super()._evaluate_round(round_id, client_ids, updates)
        for listener in self.round_listeners:
            listener(round_id - 1, self.round_totals, self)
