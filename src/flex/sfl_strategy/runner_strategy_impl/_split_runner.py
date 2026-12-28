import random
from functools import partial
from time import perf_counter

from flex.fed_strategy.runner_strategy import RunnerStrategy
from flex.ml_utils.communication import ByteMeter
from flex.ml_utils.training_utils import TrainingUtils
from flex.sfl.metrics.split_profiler import SplitProfiler
from flex.sfl.metrics.round_traffic import SplitRoundTraffic
from flex.sfl.protocol.cut_exchange import CutExchange

TRAFFIC_FIELDS = ("activation_up", "label_up", "cut_grad_down", "adapter_up", "adapter_down")

# Protocol of the yaml strategy names; the runner yaml can override any key.
PRESETS = {
    "sfl": {"rear_mode": "shared", "front_sync": "fedavg"},
    "sfl_roundavg": {"rear_mode": "round_average", "front_sync": "fedavg"},
    "sfl_aligned": {"rear_mode": "round_average", "front_sync": "fedavg"},
}


class _LoaderView:
    """Batches of one client node, taken from its data loader."""

    def __init__(self, node):
        self.node = node

    def train_batches(self, round_id, epoch):
        return iter(self.node.node_var.data_loader.data_loader)


class SplitRunnerStrategy(RunnerStrategy):
    """
    Run synchronous front broadcasts with one fresh cut graph per minibatch.

    A round is: every participant visits the server batch by batch (forward, server step,
    backward), then the server commits the rear and aggregates the fronts, then the new
    fronts are broadcast. Rounds are 1..protocol["rounds"]; round 0 is only the optional
    evaluation of the initial models done by the entry.
    """

    traffic_policy = SplitRoundTraffic

    def __init__(self, runner, args, client_nodes, server_node):
        super().__init__(runner)
        self._strategy_type = "split"
        self.args = args
        self.client_nodes = list(client_nodes)
        self.server_node = server_node
        self.completed_round = 0
        self.server = None
        self.protocol = None
        self.byte_meter = ByteMeter()
        self.set_node_connection()

    def _create_inner(self, client_nodes, server_nodes) -> None:
        return

    def configure(self, job, views, *, on_round_end, on_batch_end=None):
        self.protocol = job["protocol"]
        run = job["run"]
        self.seed = run["seed"]
        self.profile = run.get("profile", False)
        self.views = views
        self.on_round_end = on_round_end
        self.on_batch_end = on_batch_end

    def _configure_from_yaml(self):
        """
        Configure from the runner yaml, for runs driven by FedRunner and the yaml nodes: batches
        come from each client's data loader, participants from the server's selector, and every
        round ends with the server's evaluation and record.
        """
        preset = PRESETS.get(self.args.strategy_name, PRESETS["sfl"])
        rear_mode = self.args.get("rear_mode", preset["rear_mode"])
        keeps_slots = self.server_node.strategy._args.preserve_optimizer_state and rear_mode == "round_average"
        protocol = {
            "rear_mode": rear_mode,
            "front_sync": self.args.get("front_sync", preset["front_sync"]),
            "rear_optimizer_history": "per_client" if keeps_slots else "shared",
            "rounds": int(self.args.get("training_rounds")),
            "local_epochs": int(self.args.get("local_epochs", 1)),
            "participant_source": "server",
            "bytes_per_value": self.args.get("bytes_per_value", "actual"),
        }
        self.configure({"protocol": protocol, "run": {"seed": 0}},
                       {node.node_id: _LoaderView(node) for node in self.client_nodes},
                       on_round_end=self._evaluate_round)
        self.server_node.prepare(TrainingUtils.build_training_header(self.server_node), self.client_nodes)

    def _evaluate_round(self, round_id, client_ids, updates):
        self.server_node.evaluate()
        self.server_node.record_evaluation()

    def initialize(self):
        if self.server is not None:
            return
        self.server = self.server_node.strategy
        self.server.initialize(self.client_nodes, self.protocol)
        self._check_optimizer_state_alignment()
        self.last_visit_round = {node.node_id: 0 for node in self.client_nodes}
        self._reset_round()
        self.simulate_server_broadcast_process()
        self.round_traffic = self.traffic_policy(self.byte_meter, self.traffic)

    def _check_optimizer_state_alignment(self):
        """
        A round-average rear reproduces FedAvg only if it keeps optimizer slots exactly when the
        clients keep theirs; a silent mismatch drifts from round 2 on, so refuse to run.
        """
        rear = self.server.rear_state
        if rear.mode != "round_average":
            return
        keeps = rear.history == "per_client"
        for node in self.client_nodes:
            if node.strategy.preserve_optimizer_state != keeps:
                raise ValueError(
                    "preserve_optimizer_state must match on the clients and the rear "
                    f"(client={node.strategy.preserve_optimizer_state}, "
                    f"rear per_client history={keeps}); a round-average rear only mirrors FedAvg "
                    "when both share the same optimizer-state policy."
                )

    def _reset_round(self):
        self.train_rows = []
        self.round_times = {}
        self.traffic = {node.node_id: dict.fromkeys(TRAFFIC_FIELDS, 0) for node in self.client_nodes}

    def simulate_server_broadcast_process(self):
        sent = self.server.broadcast_front(self.client_nodes, bytes_per_value=self.protocol.get("bytes_per_value"))
        for client_id, size in sent.items():
            self.traffic[client_id]["adapter_down"] += size

    def simulate_client_local_training_process(self, round_id, participants):
        return [self.run_visit(round_id, node) for node in participants]

    def simulate_server_update_process(self, updates):
        return self.server.finish_round(updates)

    def participants_for(self, round_id):
        if self.protocol.get("participant_source") == "server":
            return self.server_node.select_clients(self.client_nodes)
        rng = random.Random(f"{self.seed}:{round_id}")
        clients = list(self.client_nodes)
        count = self.protocol.get("participants_per_round", len(clients))
        if not 1 <= count <= len(clients):
            raise ValueError("participants_per_round must be within the client roster")
        if count < len(clients):
            clients = [clients[i] for i in sorted(rng.sample(range(len(clients)), count))]
        order = self.protocol.get("participant_order", "seeded_per_round")
        if order == "seeded_per_round":
            rng.shuffle(clients)
        elif order == "reverse":
            clients.reverse()
        elif order != "fixed":
            raise ValueError(f"Unknown participant order: {order}")
        return clients

    def run_visit(self, round_id, node):
        client_id, client = node.node_id, node.strategy
        started = perf_counter()
        rear = self.server.rear_state
        rear.activate(client_id)
        row = {"client_id": client_id, "loss_sum": 0.0, "correct": 0, "n_examples": 0, "steps": 0}
        resources = getattr(self, "_resource_manager", None)
        # 前端从本次访问开始借用，所有 batch 完成后归还。后端仍由服务器按原协议更新。
        batches = partial(self._train_batches, round_id, node, row)
        if resources:
            weights = resources.visit(node, batches)
        else:
            client.begin_visit()
            batches()
        # AMP visits can report the actual count when overflow skips an optimizer step.
        row.setdefault("front_optimizer_steps", row["steps"] if client.train_front else 0)
        rear_steps = rear.steps_optimizer_per_batch and rear.optimizer is not None
        row.setdefault("rear_optimizer_steps", row["steps"] if rear_steps else 0)
        record = {"n_examples": row["n_examples"], "steps": row["steps"]}
        update = client.create_update(record, weights) if resources else client.end_visit(record)
        if self.server.front_sync.method != "local":
            update["updated_weights"], size = self.server.front_sync.transfer(
                update["updated_weights"], bytes_per_value=self.protocol.get("bytes_per_value"))
            self.traffic[client_id]["adapter_up"] += size
        rear.finish_visit(client_id, update["train_record"]["data_sample_num"])
        row["visit_seconds"] = perf_counter() - started - row.get("recovery_seconds", 0)
        self.train_rows.append(row)
        return update

    def _train_batches(self, round_id, node, row):
        """Keep the visit boundary stable for diagnostics that observe the actual batches."""
        view = self.views[node.node_id]
        profiler = SplitProfiler(row, enabled=self.profile)
        with profiler.models(node.node_var, self.server_node.node_var):
            for epoch in range(self.protocol["local_epochs"]):
                for inputs, labels in view.train_batches(round_id, epoch):
                    loss, stats = self._train_batch(node, inputs, labels, profiler)
                    row["loss_sum"] += loss * stats["n_examples"]
                    row["correct"] += stats["correct"]
                    row["n_examples"] += stats["n_examples"]
                    row["steps"] += 1
                    if self.on_batch_end is not None:
                        self._notify_batch_end(round_id, node.node_id, row)

    def _train_batch(self, node, inputs, labels, profiler):
        """One cut exchange, including the tensors that cross each way."""
        client = node.strategy
        exchange = CutExchange(self.traffic[node.node_id], getattr(node.node_var, "cut_compressor", None))
        phase = "front_local_step" if client.train_front and not client.needs_cut_grad else "front_forward"
        with profiler.step(phase, node.node_var.device):
            activation = client.prepare_upload(inputs, labels)
        activation = exchange.uplink(activation, labels)
        with profiler.step("rear_step", self.server_node.node_var.device):
            cut_grad, loss, stats = self.server.step(activation, labels, need_cut_grad=client.needs_cut_grad)
        if cut_grad is not None:
            cut_grad = exchange.downlink(cut_grad)
            with profiler.step("front_backward", node.node_var.device):
                client.backward(cut_grad)
        return loss, stats

    def _notify_batch_end(self, round_id, client_id, row):
        probe_start = perf_counter()
        counts = self.traffic[client_id]
        visit_bytes = counts["activation_up"] + counts["label_up"] + counts["cut_grad_down"]
        self.on_batch_end(round_id, client_id, row["steps"], visit_bytes)
        row["recovery_seconds"] = row.get("recovery_seconds", 0) + perf_counter() - probe_start

    def run_round(self, round_id, participants):
        start = perf_counter()
        self._reset_round()
        resources = getattr(self, "_resource_manager", None)
        if resources:
            resources.begin_round(participants)
        self.server.rear_state.begin_round()
        updates = self.simulate_client_local_training_process(round_id, participants)
        visits_end = perf_counter()
        old_version = self.server.front_sync.version
        version = self.simulate_server_update_process(updates)
        aggregate_end = perf_counter()
        if version != old_version:
            self.simulate_server_broadcast_process()
        end = perf_counter()
        probe_seconds = sum(row.get("recovery_seconds", 0) for row in self.train_rows)
        self.round_times = {
            "train_visits_seconds": visits_end - start - probe_seconds,
            "aggregate_seconds": aggregate_end - visits_end,
            "broadcast_seconds": end - aggregate_end,
            "training_seconds": end - start - probe_seconds,
        }
        if self.on_batch_end is not None:
            self.round_times["recovery_seconds"] = probe_seconds
        self.completed_round = round_id
        self.round_totals = self.round_traffic.finish_round(round_id, self.traffic)
        client_ids = [node.node_id for node in participants]
        self.last_visit_round.update(dict.fromkeys(client_ids, round_id))
        self.on_round_end(round_id, client_ids, updates)
        if resources:
            resources.after_round()

    def run(self):
        if self.protocol is None:
            self._configure_from_yaml()
        self.initialize()
        for round_id in range(self.completed_round + 1, self.protocol["rounds"] + 1):
            self.run_round(round_id, self.participants_for(round_id))
