"""Working models, shared datasets and client-local training state."""
from copy import deepcopy
import json

from ..dataset_loader_adapter import DatasetLoaderAdapter
from ..object_cache import ObjectCache
from ..object_pool import ObjectPool
from ..resource_manager_args import UnsupportedResources


class ObjectCache_FullModel(ObjectCache):
    def __init__(self):
        super().__init__()
        self._model_keys, self._dataset_keys = {}, {}

    def clear(self):
        self._model_keys.clear()
        self._dataset_keys.clear()
        self._memory = None
        super().clear()

    def initialize(self, mode, device, memory, budget):
        self._device, self._memory = device, memory
        self._limits = (1, 1) if mode == "resident" else (budget.max_idle_per_pool, budget.max_live_per_pool)
        return self

    @staticmethod
    def check_client(node):
        from ...model_trainer.trainer._model_trainer_glue import ModelTrainer_GLUE
        from ...model_trainer.trainer._model_trainer_standard import ModelTrainer_Standard

        trainer, strategy = node.node_var.trainer, node.strategy
        if type(trainer) not in (ModelTrainer_Standard, ModelTrainer_GLUE):
            raise UnsupportedResources(f"{node.node_id}: require Standard Trainer or GLUE Trainer")
        if not (strategy.is_offload_weights_to_cpu() and strategy._auto_offload):
            raise UnsupportedResources(f"{node.node_id}: require CPU update export")
        if type(trainer) is ModelTrainer_GLUE and (
                trainer._ema is not None or getattr(trainer.trainer_args, "scheduler", None) is not None):
            raise UnsupportedResources(f"{node.node_id}: GLUE cache does not support EMA or a scheduler")

    def bind_client(self, node, resource_map, *, layout, view):
        group = self.bind_model_and_data(node, resource_map, layout, view)
        key, var = node.node_id, node.node_var
        # Rank-adaptive clients rebuild a cold optimizer after each broadcast.
        args = node.strategy._args
        strategy = args.strategy_name.lower()
        preserve = strategy in ("fedavg", "ffa_lora") and args.preserve_optimizer_state
        state = var.persistent_optimizer_state if preserve else None
        if state is not None and (var.optimizer_state_key or ())[:2] != (key, strategy):
            raise ValueError(f"{key}: optimizer snapshot owner or strategy missing or mismatched")
        resource_map.bind_private(key, self, preserve_optimizer_state=preserve, optimizer_state=state)
        return group

    def bind_model_and_data(self, node, resource_map, layout, view):
        key, var = node.node_id, node.node_var
        group = self.get_model_key(node), layout.group
        pool_key = key if resource_map.mode == "resident" else group
        model_pool = self.register_model(pool_key, var.model, layout.size)
        loader, dataset, rows = view or DatasetLoaderAdapter.get_dataset_view(var.data_loader)

        resource_map.bind(key, "model_pool", model_pool, cache=self)
        resource_map.bind(key, "dataset", self.register_dataset(dataset), cache=self)
        resource_map.bind_private(key, self, data_loader=loader, sample_indices=rows, trainer=var.trainer,
                                  weight_dtypes=layout.dtypes, weight_shapes=layout.shapes)
        return group

    @staticmethod
    def get_model_key(node):
        """Algorithm-specific settings. ResourceMapGenerator also checks the module and tensor layout."""
        var = node.node_var
        model = var.model
        if hasattr(model, "template_id"):
            variant = getattr(model, "get_template_key", None)
            return type(model), model.template_id, variant() if variant else None
        # Plain torch modules supplied by an application have no factory identity.
        config = var.config_dict.get("nn_model", {})
        try:
            settings = json.dumps(config, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as err:
            raise UnsupportedResources("Model configuration cannot be compared safely") from err
        return type(var.model), settings

    def register_model(self, group, template, size):
        keys = self._model_keys
        name = keys.setdefault(group, f"model_pool.{len(keys)}" if keys else "model_pool")
        if name not in self:
            self.register(name, self.create_model_pool(template, size))
        return name

    def register_dataset(self, data):
        names = self._dataset_keys
        key = names.setdefault(id(data), f"dataset.{len(names)}" if names else "dataset")
        self.setdefault(key, data)
        return key

    def create_model_pool(self, template, size):
        memory, device = self._memory, self._device
        max_idle, max_live = self._limits
        create = self.create_model
        return ObjectPool(lambda: create(template, device), max_size=max_idle, max_live=max_live,
                          item_bytes=size, on_reserve=memory.before_allocate if memory else None,
                          on_free=memory.release if memory else None)

    @staticmethod
    def create_model(template, device):
        return deepcopy(template).to(device)
