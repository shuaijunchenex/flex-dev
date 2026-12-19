"""Central training on a completed feature or image upload."""
from copy import deepcopy

import torch

from flex.fed_strategy.server_strategy import ServerStrategy
from flex.sfl.protocol.upload_data import ReceivedCameraData


class OneShotServerStrategy(ServerStrategy):
    def __init__(self, args, server_node):
        super().__init__()
        self.create(args, server_node)

    def _create_inner(self, args, server_node):
        self._obj = server_node
        self.var = server_node.node_var
        self.var.strategy = self

    def prepare(self, logger_header, client_nodes_in):
        self._obj.set_client_nodes(client_nodes_in)
        self.var.training_logger.begin(logger_header)
        self.received = ReceivedCameraData(self.var.data_loader.images, self.var.config_dict)

    def select_clients(self, available_clients):
        count = self.var.config_dict["client_selection"]["number"]
        return self.var.client_selection.select(available_clients, count)

    def receive_client_updates(self, client_updates):
        self.received.accept(*client_updates)

    def finish_upload(self):
        self.received.check_complete()
        var = self.var
        var.data_loader = self.received
        var.test_data_loader = self.received
        var.model_evaluator.val_loader = self.received
        var.trainer.set_train_loader(self.received)
        # Evaluation parks its model on CPU. Keep the training parameters and AdamW
        # moments bound to the same device throughout the server-only epochs.
        if torch.device(var.device).type != "cpu":
            var.model_evaluator.change_model(deepcopy(var.model))
        # Bind the optimizer only after moving parameters to their training device.
        var.model.to(var.device)
        var.optimizer = var.optimizer_builder.rebuild(var.model.parameters())
        var.trainer.set_optimizer(var.optimizer)
        self.epoch = 0
        var.trainer.trainer_args.total_epochs = var.config_dict["general"]["training_rounds"]

    def run(self):
        # Keep the same optimizer, dynamic scale and batch RNG across server epochs.
        trainer = self.var.trainer
        # Standard.train_step reads the progress counters normally set by Standard.train.
        self.epoch += 1
        trainer._epoch_idx = self.epoch
        return trainer.train_step()

    def evaluate(self):
        self.var.model_weight = self.var.model.state_dict()
        evaluator = self.var.model_evaluator
        if evaluator.model is not self.var.model:
            evaluator.update_model(self.var.model_weight)
        self._obj.eval_results = evaluator.evaluate()

    def record_evaluation(self):
        self.var.training_logger.record(self._obj.eval_results)

    def aggregation(self):
        raise NotImplementedError("One-shot uploads contain examples, not client weights")

    def broadcast(self):
        raise NotImplementedError("One-shot training has no model broadcast")
