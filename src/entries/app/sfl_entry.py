"""
Entry class for SFL sample (no LoRA-specific settings).
"""

from collections import defaultdict
from heapq import heapify, heappop, heappush

from torch.utils.data import Subset

from flex.fed_node import FedNodeVars, FedNodeEventArgs
from flex.fed_runner import FedRunner
from flex.ml_utils import AppEntry, console
from flex.fl_algorithms.noniid.noniid_data_generator import NoniidDataGenerator
from flex.ml_data_loader.dataset_loader_factory import DatasetLoaderFactory
from flex.ml_data_loader.dataset_loader_args import DatasetLoaderArgs


class SampleAppEntry(AppEntry):
    def __init__(self):
        super().__init__()

        # Define runner, client, server, edge yaml variables, can be set outside manually
        self.runner_yaml = None
        self.client_yaml = None
        self.edge_yaml = None
        self.server_yaml = None

    # override
    def run(self, device='cpu', training_rounds=50):
        # Yamls - if yamls are None, get yaml from app config file automatically
        if self.runner_yaml is None:
            self.runner_yaml = self.get_app_object("runner")
        if self.client_yaml is None:
            self.client_yaml = self.get_app_object("client_yaml")
        if self.edge_yaml is None:
            self.edge_yaml = self.get_app_object("edge_yaml")
        if self.server_yaml is None:
            self.server_yaml = self.get_app_object("server_yaml")

        # Training rounds
        self.fed_runner = FedRunner()  # Runner
        self.fed_runner.training_rounds = training_rounds
        self.fed_runner.with_yaml(self.runner_yaml)
        self.fed_runner.create_nodes()
        self.fed_runner.create_run_strategy()

        # Prepare server node and var
        server_var = FedNodeVars(self.server_yaml)
        server_var.set_device(device)
        server_var.prepare()
        self.__attach_event_handler(server_var)
        server_var.owner_nodes = self.fed_runner.server_node  # Two way binding
        self.fed_runner.server_node.node_var = server_var
        self.fed_runner.server_node.prepare_strategy()
        self.fed_runner.server_node.node_var = server_var

        client_loaders = self._prepare_client_loaders(server_var.data_loader)

        # Prepare each client node and var
        client_var_list = []
        for index, node in enumerate(self.fed_runner.client_node_list):
            client_var = FedNodeVars(self.client_yaml, is_clone_dict=True)
            # Manually set data loader before prepare to satisfy trainer dependencies
            client_var.data_loader = client_loaders[index]
            client_var.data_sample_num = client_var.data_loader.data_sample_num
            client_var.set_device(device)
            client_var.prepare()
            
            self.__attach_event_handler(client_var)

            # Two way binding
            client_var.owner_nodes = node
            node.node_var = client_var
            node.prepare_strategy()
            client_var_list.append(client_var)

        self.fed_runner.run()

        return

    def _prepare_client_loaders(self, loader):
        train = loader.data_loader
        task_type = getattr(loader, "task_type", None)
        grouped_text = task_type == "nlp" and hasattr(train.dataset, "client_ids")
        if grouped_text:
            subsets = self._grouped_text_subsets(train.dataset, self.fed_runner.client_node_count)
            client_data = self.client_yaml.get("data_loader", {})
            batch_size = client_data.get("batch_size", train.batch_size)
            shuffle = client_data.get("shuffle", True)
            num_workers = client_data.get("num_workers", train.num_workers)
        else:
            subsets = NoniidDataGenerator(train).generate_noniid_data(
                distribution_config=self.server_yaml["data_distribution"],
            )
            batch_size, shuffle, num_workers = 64, True, 0

        base_seed = int(self.server_yaml.get("client_selection", {}).get("random_seed", 42))
        loaders = []
        for index, subset in enumerate(subsets):
            args = DatasetLoaderArgs({
                "name": "custom", "dataset": subset, "batch_size": batch_size,
                "shuffle": shuffle, "num_workers": num_workers,
                "generator_seed": base_seed + index,
            })
            if grouped_text:
                args.task_type = task_type
                args.collate_fn = train.collate_fn
            loaders.append(DatasetLoaderFactory.create(args))
        return loaders

    @staticmethod
    def _grouped_text_subsets(dataset, client_count):
        rows_by_client = defaultdict(list)
        for index, client_id in enumerate(dataset.client_ids):
            rows_by_client[client_id].append(index)
        if not 1 <= client_count <= len(rows_by_client):
            raise ValueError(
                f"SFL needs between one and {len(rows_by_client)} clients for this text split, "
                f"got {client_count}."
            )

        # Assign each native client group intact, placing larger groups first.
        assignments = [[] for _ in range(client_count)]
        loads = [(0, index) for index in range(client_count)]
        heapify(loads)
        for _, rows in sorted(rows_by_client.items(), key=lambda item: (-len(item[1]), item[0])):
            size, index = heappop(loads)
            assignments[index].extend(rows)
            heappush(loads, (size + len(rows), index))
        return [Subset(dataset, sorted(rows)) for rows in assignments]

    # Attach events to node variable object
    def __attach_event_handler(self, node_var):
        node_var.attach_event("on_prepare_data_loader", self.on_prepare_data_loader)
        node_var.attach_event("on_prepare_model", self.on_prepare_model)
        node_var.attach_event("on_prepare_loss_func", self.on_prepare_loss_func)
        node_var.attach_event("on_prepare_optimizer", self.on_prepare_optimizer)
        node_var.attach_event("on_prepare_strategy", self.on_prepare_strategy)
        node_var.attach_event("on_prepare_extractor", self.on_prepare_extractor)
        node_var.attach_event("on_prepare_model", self.on_prepare_model)
        node_var.attach_event("on_prepare_loss_func", self.on_prepare_loss_func)
        node_var.attach_event("on_prepare_data_distribution", self.on_prepare_data_distribution)
        node_var.attach_event("on_prepare_data_handler", self.on_prepare_data_handler)
        node_var.attach_event("on_prepare_client_selection", self.on_prepare_client_selection)
        node_var.attach_event("on_prepare_trainer", self.on_prepare_trainer)
        node_var.attach_event("on_prepare_aggregation", self.on_prepare_aggregation)
        node_var.attach_event("on_prepare_extractor", self.on_prepare_extractor)
        node_var.attach_event("on_prepare_strategy", self.on_prepare_strategy)
        node_var.attach_event("on_prepare_training_logger", self.on_prepare_training_logger)

    # Event handlers
    # region
    def on_prepare_data_loader(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_data_loader event")
        return

    def on_prepare_model(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_model event")
        return

    def on_prepare_optimizer(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_optimizer event")
        return

    def on_prepare_loss_func(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_loss_func event")
        return

    def on_prepare_data_distribution(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_data_distribution event")
        return

    def on_prepare_data_handler(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_data_handler event")
        return

    def on_prepare_client_selection(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_client_selection event")
        return

    def on_prepare_trainer(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_training event")
        return

    def on_prepare_aggregation(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_aggregation event")
        return

    def on_prepare_strategy(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_strategy event")
        return

    def on_prepare_extractor(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_extractor event")
        return

    def on_prepare_training_logger(self, args: FedNodeEventArgs):
        console.warn("TODO: on_prepare_training_logger event")
        return
    # endregion
