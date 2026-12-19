import time

from ...ml_utils.tqdm_utils import pbar

from flex.fed_strategy.strategy_args import StrategyArgs
from ...ml_utils import console
from ...ml_utils.model_utils import ModelUtils
from ...ml_utils.training_utils import TrainingUtils
from ...fl_algorithms.aggregation.fed_aggregator_facotry import FedAggregatorFactory
from ...fl_algorithms.selection.fed_client_selector_factory import FedClientSelectorFactory
from ...fed_runner import FedRunner
from ...fed_strategy.runner_strategy import RunnerStrategy 
from ...fed_node import FedNodeClient, FedNodeServer

class FedAvgRunnerStrategy(RunnerStrategy):

    def __init__(self, runner: FedRunner, args, client_node, server_node) -> None:
        super().__init__(runner) #TODO: modify runner object declaration
        self._strategy_type = "fedavg"
        self.args = args
        self.client_nodes : list[FedNodeClient]= client_node
        self.server_node : FedNodeServer = server_node
        self.set_node_connection()

    def _create_inner(self, client_node, server_node) -> None:
       
        return self
    
    def prepare(self, logger_header) -> None:
        self.server_node.prepare(logger_header, self.client_nodes)
        return

    def simulate_client_local_training_process(self, participants):
        for client in participants:
            console.info(f"\n[{client.node_id}] Local training started")
            updated_weights, train_record = client.strategy.run_local_training()

            # ── Release GPU memory before next client ──────────────────
            resources = getattr(self, "_resource_manager", None)
            if resources is None:
                ModelUtils.release_gpu_memory()
            else:
                resources.after_client()

            yield {
                "updated_weights": updated_weights,
                "train_record": train_record
            }

    def simulate_server_broadcast_process(self):
        self.server_node.broadcast(self.client_nodes)
        return
    
    def simulate_server_update_process(self, weight):
        self.server_node.strategy.server_update(weight)
        return

    def get_downlink_decoder(self):
        return None

    def run(self) -> None:
        print("Running [FedAvg] strategy...")
        header_data = TrainingUtils.build_training_header(self.server_node)
        self.server_node.prepare(header_data, self.client_nodes)
        self.server_node.broadcast()
        self.participants = []
        for round in pbar(range(self.args.key_value_dict.data['training_rounds'])):
           
            console.out(f"\n{'='*10} Training round {round}/{self.args.key_value_dict.data['training_rounds']}, Total participants: {len(self.client_nodes)} {'='*10}")
            
            selector = getattr(self.server_node.node_var, "client_selection", None)
            selection_interval = getattr(selector, "client_selection_round", 1)
            if round % selection_interval == 0:
                self.participants = self.server_node.select_clients(self.client_nodes)
                console.info(f"Round: {round}, Select {len(self.participants)} clients: ', '").ok(f"{', '.join(map(str, self.participants))}")

            resources = getattr(self, "_resource_manager", None)
            if resources is not None:
                decoder = self.get_downlink_decoder() if resources.prefetch_ring else None
                resources.begin_round(self.participants, decoder)
            client_updates = list(self.simulate_client_local_training_process(self.participants))

            self.server_node.receive_client_updates(client_updates)

            self.server_node.aggregation()

            self.server_node.apply_weight()

            self.server_node.broadcast()

            self.server_node.evaluate()

            self.server_node.record_evaluation()

            # ── Save aggregated global weights for post-hoc norm analysis ──
            _node_vars = self.server_node.node_var
            _logger = getattr(_node_vars, "training_logger", None)
            _weight = getattr(_node_vars, "aggregated_weight", None) \
                   or getattr(_node_vars, "model_weight", None)
            if _logger is not None and _weight is not None:
                _saved = _logger.save_weights_if_enabled(_weight, round)
                if _saved:
                    console.debug(f"[FedAvg] Round {round} weights saved → {_saved}")

            self._on_round_end(round, self.participants, client_updates)
            if resources is not None:
                resources.after_round()

            console.out(f"{'='*10} Round {round}/{self.args.key_value_dict.data['training_rounds']} End{'='*10}")

        return

    def _on_round_end(self, round_index: int, participants: list, client_updates: list) -> None:
        """
        Hook after a round's aggregation, broadcast and evaluation; subclasses meter or record the round.
        """
        return
        
