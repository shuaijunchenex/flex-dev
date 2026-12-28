"""One upload phase followed by server-only epochs."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import torch

from flex.fed_strategy.runner_strategy import RunnerStrategy
from flex.ml_utils.path_utils import PathUtils
from flex.ml_utils.training_utils import TrainingUtils
from flex.sfl.cache import UploadCache
from flex.sfl.metrics.one_shot_traffic import OneShotTraffic


class OneShotRunnerStrategy(RunnerStrategy):
    def __init__(self, runner, args, client_nodes, server_node):
        super().__init__(runner)
        self.create(args, client_nodes, server_node)
        self.round_listeners = []
        self.traffic = None
        self.timings = dict(encode_seconds=0.0, receive_seconds=0.0, epochs=[])

    def _create_inner(self, client_nodes, server_nodes):
        self.client_nodes = list(client_nodes)
        self.server_node = server_nodes
        self.set_node_connection()

    def simulate_client_local_training_process(self, node):
        """Clients encode, with no backward or optimizer step."""
        var = node.node_var
        config = var.config_dict
        resources = getattr(self, "_resource_manager", None)
        bindings = resources.resource_map if resources else None
        loader = bindings.get(node.node_id, "data_loader") if bindings else var.data_loader
        settings = self.server_node.node_var.config_dict["cache"]
        cache = UploadCache(
            Path(PathUtils.resolve_path(settings["root"])) if settings["enabled"] else Path("."),
            enabled=settings["enabled"],
            upload=config["upload"], seed=config["general"]["seed"], model_config=config.get("nn_model"),
            model=var.model if "nn_model" in config else None, extraction_dtype=node.strategy.extraction_dtype,
            model_digest=bindings.get(node.node_id, "model_digest") if bindings and "nn_model" in config else None,
            data_config=config["data_loader"])

        def encode(*args, **kwargs):
            start = perf_counter()
            # 仅未命中的批次会调用 encode。全部命中时不借用或创建工作模型。
            if resources and cache.features:
                node.strategy.prepare_encoder(visit)
            result = node.strategy.encode(*args, **kwargs)
            self.timings["encode_seconds"] += perf_counter() - start
            return result

        with ExitStack() as visit:
            visit.callback(node.strategy.finish_upload)
            for split, rows, ids, images, labels in loader:
                batch, hit = cache.get_or_encode(encode, images, labels, training=split == "train", sample_ids=ids)
                start = perf_counter()
                self.server_node.receive_client_updates((split, rows, batch, labels))
                self.timings["receive_seconds"] += perf_counter() - start
                self.traffic.record(node.node_id, split, batch, labels, hit)
        if resources:
            resources.record_visit(node.node_id)
            resources.after_client()

    def simulate_server_broadcast_process(self):
        raise NotImplementedError("One-shot training has no model broadcast")

    def simulate_server_update_process(self):
        return self.server_node.strategy.run()

    def _synchronize(self):
        device = torch.device(self.server_node.node_var.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run(self):
        if self.traffic is not None:
            raise RuntimeError("Upload has already started for this runner")
        server = self.server_node
        participants = [node.node_id for node in self.client_nodes]
        self.traffic = OneShotTraffic(participants, server.node_var.config_dict["upload"]["type"])
        self.byte_meter = self.traffic.meter
        server.prepare(TrainingUtils.build_training_header(server), self.client_nodes)
        selected = server.select_clients(self.client_nodes)
        if sorted(node.node_id for node in selected) != sorted(participants):
            raise ValueError("One-shot training requires every client exactly once")
        start = perf_counter()
        for node in selected:
            self.simulate_client_local_training_process(node)
        # 后续训练只用服务端模型，提前释放上传阶段的空闲编码器。
        resources = getattr(self, "_resource_manager", None)
        if resources:
            resources.collect()
        server.strategy.finish_upload()
        self._synchronize()
        self.timings["preparation_seconds"] = perf_counter() - start

        # Dropout and server training must be independent of cache hits and client order.
        TrainingUtils.set_seed_all(self._args.get("seed"))
        for epoch in range(1, int(self._args.get("training_rounds")) + 1):
            start = perf_counter()
            stats = self.simulate_server_update_process()
            self._synchronize()
            end = perf_counter()
            with torch.random.fork_rng(devices=[]):
                server.evaluate()
                server.record_evaluation()
            self._synchronize()
            self.timings["epochs"].append(dict(
                epoch=epoch, train_seconds=end - start, evaluation_seconds=perf_counter() - end,
                train_samples=stats["num_samples"], batches=stats["num_batches"], train_loss=stats["keras_loss"]))
            for listener in self.round_listeners:
                listener(epoch - 1, self.traffic.for_epoch(epoch), self)
