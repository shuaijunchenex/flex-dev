"""One manager owns a run's generated map, borrowed models and cleanup."""
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager, nullcontext
import gc
from itertools import chain
from threading import Lock
from time import perf_counter
from uuid import uuid4
import warnings

import torch

try:
    import psutil
except ImportError:
    psutil = None

from ..ml_utils import console
from ..ml_utils.model_utils import ModelUtils
from .resource_map import ResourceMap
from .object_cache_factory import ObjectCacheFactory
from .resource_manager_args import ResourceManagerArgs, UnsupportedResources
from .dataset_loader_adapter_factory import DatasetLoaderAdapterFactory
from .resource_map_generator import ResourceMapGenerator
from .object_pool import ObjectPool
from .prefetch_ring import PrefetchRing
from .training_utils import ResourceTrainingUtils


_MIB = 1 << 20


class ResourceManager:
    def __init__(self, config_dict=None, *, resource_map_generator=None):
        self._defaults = config_dict
        if isinstance(config_dict, dict):
            self._defaults = ResourceManagerArgs(config_dict, injected=True)
        self.args = self._defaults
        self.object_cache_factory = ObjectCacheFactory()
        self.resource_map_generator = resource_map_generator or ResourceMapGenerator()
        self._active = Lock()
        self._stack = ExitStack()
        self._reset_session()

    @classmethod
    def create_session(cls, runner):
        injected = runner._injected_cache is not None
        manager = runner._injected_cache if injected else cls()
        args = manager._defaults or ResourceManagerArgs(runner._yaml, injected=injected)
        general = runner._yaml.get("general") or {}
        enabled = (general.get("train_optimization") or {}).get("resource_cache", True)
        if injected and (not args.enabled or enabled is False):
            raise ValueError("with_cache conflicts with resource_cache: false")
        if not args.enabled:
            if "resource_cache_options" in general:
                warnings.warn("resource_cache_options provided with cache disabled", stacklevel=3)
            return nullcontext()

        args.check_role(general)
        for node in filter(None, [runner.server_node, *runner.client_node_list]):
            config = getattr(node.node_var, "config_dict", {}) or {}
            args.check_role(config.get("general") or {})
        return manager.session(runner, args, "programmatic" if injected else "yaml")

    def register_cache_factory(self, algorithm, factory):
        self.object_cache_factory.register(algorithm, factory)
        return self

    @contextmanager
    def session(self, runner, options=None, source="programmatic"):
        if not self._active.acquire(blocking=False):
            raise RuntimeError("ResourceManager already active")
        with ExitStack() as stack:
            stack.callback(self._active.release)
            runner.check_previous_round()
            try:
                self.initialize(runner, options, source)
            except UnsupportedResources as exc:
                if self.args.fallback == "error":
                    raise
                self.stats.update(fallback_reason=str(exc), data_cache_bytes=0, data_cache_datasets=0)
                warnings.warn(f"Using legacy client training: {exc}", RuntimeWarning, stacklevel=3)
            else:
                if self.args.diagnostics.level != "off":
                    stack.callback(self.report_stats, self.stats)
                stack.callback(self.clear)
            try:
                yield self if self.resource_map else None
            except BaseException as error:
                if self._round is not None:
                    progress = dict(self._round, published=self.stats["visits"] - self._round_start)
                    runner._incomplete_round = progress
                    self.stats["incomplete_round"] = progress.copy()
                ObjectPool.cleanup_after_error(error, stack.close)
                raise

    def initialize(self, runner, options=None, source="programmatic"):
        from flex.sfl_strategy.runner_strategy_impl._one_shot_runner import OneShotRunnerStrategy

        if self.resource_map is not None:
            raise RuntimeError("ResourceManager already initialized")
        start = perf_counter()
        if options is None:
            options = self._defaults or ResourceManagerArgs(runner._yaml, injected=True)
        self.args = options if isinstance(options, ResourceManagerArgs) else ResourceManagerArgs.from_options(options)
        stats = self.stats = runner.cache_stats = dict(
            session_id=uuid4().hex, source=source, enabled=False,
            effective_mode="legacy", fallback_reason=None, data_mode="existing")
        device = self.get_training_device(runner, self.object_cache_factory)
        upload = isinstance(runner.runner_strategy, OneShotRunnerStrategy)
        if upload and self.args.data_mode != "existing":
            raise UnsupportedResources("One-shot uploads require CPU uint8 images")
        stats.update(registered_clients=len(runner.client_node_list), evictions=0,
                     data_cache_bytes=0, data_cache_datasets=0)
        setup = ExitStack()
        try:
            setup.callback(self._reset_session)
            self.initialize_memory(device, self.args)
            self._generate_resource_map(runner, setup)
            self._bind_strategies(runner, setup)
            # model_mode 决定各端从哪个池借模型，prefetch 决定何时准备下一端。
            # 每次运行复用一个环。ExitStack 逆序清理，先停后台线程，再关闭模型池。
            if self.args.prefetch and not upload:
                self.prefetch_ring = PrefetchRing(self)
                setup.callback(self.prefetch_ring.close)
            stats.update(enabled=True, effective_mode=self.resource_map.mode, data_mode=self.args.data_mode,
                         model_bytes=self.resource_map.model_bytes, model_groups=self.resource_map.model_groups,
                         algorithms=list(self.resource_map.caches), map_seconds=perf_counter() - start,
                         models_created=0, hits=0, visits=0)
        except BaseException as error:
            ObjectPool.cleanup_after_error(error, setup.close)
            raise
        self._stack = setup

    def _generate_resource_map(self, runner, setup):
        bindings = self.resource_map = ResourceMap()
        setup.callback(bindings.clear)
        try:
            views = {}
            if self.args.data_mode == "gpu_uint8":
                views = DatasetLoaderAdapterFactory.prepare_data(runner.client_node_list, self, setup)
            self.resource_map_generator.generate(runner, manager=self, target=bindings, views=views)
            setup.callback(self.record_model_stats, bindings.get_model_pools(), self.stats)
        finally:
            # A later factory can fail after an earlier one has warmed up its pools.
            caches = bindings.caches.values()
            for cache in caches:
                setup.callback(cache.clear)
            values = chain.from_iterable(cache.values() for cache in caches)
            self._pools = dict.fromkeys(value for value in values if isinstance(value, ObjectPool))
            for pool in self._pools:
                setup.callback(pool.close)

    def _bind_strategies(self, runner, setup):
        if self.args.diagnostics.validate_bindings:
            params = chain.from_iterable(model.parameters() for model in self.resource_map.templates)
            self._trainability = tuple((p, p.requires_grad) for p in params)

        strategies = [runner.runner_strategy, *(n.strategy for n in runner.client_node_list)]
        if any(hasattr(strategy, "_resource_manager") for strategy in strategies):
            raise RuntimeError("Strategy already has an active resource manager")
        for strategy in strategies:
            strategy._resource_manager = self
            setup.callback(delattr, strategy, "_resource_manager")

    def _reset_session(self):
        self._round = None
        self._round_start = 0
        self._trainability = self._pools = ()
        self.resource_map = None
        self.prefetch_ring = None

    def clear(self):
        self._stack.close()

    @staticmethod
    def get_model_mode(args, manager, sizes):
        if not sizes:
            return "none", 0
        mode = args.model_mode
        if mode == "auto":
            unknown = manager and manager.device.type == "cuda" and args.budget.headroom_mib is None
            total = sum(sizes)
            if manager and not unknown and manager.can_fit(total):
                return "resident", total
            mode = "pooled"
        required = sum(sizes) if mode == "resident" else max(sizes)
        if manager and not manager.can_fit(required):
            raise UnsupportedResources(f"Insufficient budget for {mode} model storage")
        return mode, required

    @classmethod
    def get_training_device(cls, runner, factory=None):
        supported = cls.check_runner(runner)
        keys, trainers, devices = set(), set(), set()
        for node in runner.client_node_list:
            if not node.node_id or node.node_id in keys:
                raise ValueError(f"Invalid or duplicate node ID: {node.node_id!r}")
            keys.add(node.node_id)
            devices.add(cls.check_client(node, supported, factory))
            trainer = getattr(node.node_var, "trainer", None)
            if trainer is None:
                continue
            owned = {id(trainer), id(trainer.trainer_args)}
            if trainers.intersection(owned):
                raise ValueError("Shared trainer or arguments")
            trainers.update(owned)
        if len(devices) != 1:
            raise UnsupportedResources("Expected a nonempty single-device roster")
        device = devices.pop()
        if device.type != "cpu" and (device != torch.device("cuda:0") or torch.cuda.device_count() != 1):
            raise UnsupportedResources("Expected CPU or one visible CUDA device")
        return device

    @staticmethod
    def check_runner(runner):
        from flex.fed_strategy.runner_strategy_impl._fedavg_runner_strategy import FedAvgRunnerStrategy
        from flex.fed_strategy.runner_strategy_impl._fedavg_metered_runner_strategy import FedAvgMeteredRunnerStrategy
        from flex.fed_strategy.runner_strategy_impl._rbla_runner_strategy import RblaRunnerStrategy
        from flex.fed_strategy.runner_strategy_impl._sp_runner_strategy import SpRunnerStrategy
        from flex.fed_strategy.runner_strategy_impl._flora_runner_strategy import FloraRunnerStrategy
        from flex.fed_strategy.client_strategy_impl._fedavg_client import FedAvgClientTrainingStrategy
        from flex.fed_strategy.client_strategy_impl._ffa_lora_client import FfaLoraClientTrainingStrategy
        from flex.fed_strategy.client_strategy_impl._rbla_client import RblaClientTrainingStrategy
        from flex.fed_strategy.client_strategy_impl._sp_client import SpClientTrainingStrategy
        from flex.fed_strategy.client_strategy_impl._flora_client import FloraClientTrainingStrategy
        from flex.sfl_strategy.runner_strategy_impl._vision_split_runner import VisionSplitRunnerStrategy
        from flex.sfl_strategy.runner_strategy_impl._one_shot_runner import OneShotRunnerStrategy
        from flex.sfl_strategy.client_strategy_impl._vision_split_client import VisionSplitClientStrategy
        from flex.sfl_strategy.client_strategy_impl._vision_split_local_client import VisionSplitLocalClientStrategy
        from flex.sfl_strategy.client_strategy_impl._vision_split_lora_client import VisionSplitLoRAClientStrategy
        from flex.sfl_strategy.client_strategy_impl._frozen_feature_client import FrozenFeatureClientStrategy
        from flex.sfl_strategy.client_strategy_impl._raw_image_client import RawImageClientStrategy
        from flex.ml_utils.training_utils import TrainingUtils

        fedavg = (FedAvgClientTrainingStrategy, FfaLoraClientTrainingStrategy)
        supported = {
            FedAvgRunnerStrategy: fedavg,
            FedAvgMeteredRunnerStrategy: fedavg,
            RblaRunnerStrategy: (RblaClientTrainingStrategy,),
            SpRunnerStrategy: (SpClientTrainingStrategy,),
            FloraRunnerStrategy: (FloraClientTrainingStrategy,),
            VisionSplitRunnerStrategy: (VisionSplitClientStrategy, VisionSplitLoRAClientStrategy,
                                        VisionSplitLocalClientStrategy),
            OneShotRunnerStrategy: (FrozenFeatureClientStrategy, RawImageClientStrategy),
        }.get(type(runner.runner_strategy))
        if not supported:
            raise UnsupportedResources("Runner has no registered client lifecycle")
        flags = (runner._yaml.get("general") or {}).get("train_optimization") or {}
        if flags.get("torch_compile") or TrainingUtils.is_optimization_enabled("torch_compile"):
            raise UnsupportedResources("Compiled model")
        if runner.runner_strategy.client_nodes != runner.client_node_list:
            raise ValueError("Runner strategy and resource roster differ")
        return supported

    @staticmethod
    def check_client(node, supported, factory=None):
        from flex.sfl.protocol.one_shot_upload import OneShotUploadClientStrategy

        key, var, strategy = node.node_id, node.node_var, node.strategy
        if var is None or var.data_loader is None:
            raise ValueError(f"{key}: incomplete model, loader or trainer binding")
        # An explicitly registered subclass must still use the runner's client lifecycle.
        registered = isinstance(strategy, supported) and factory and factory.has_override(strategy._args.strategy_name)
        if type(strategy) not in supported and not registered:
            raise UnsupportedResources(f"{key}: unsupported client strategy")
        device = ResourceManagerArgs.get_device(var.device)
        if isinstance(strategy, OneShotUploadClientStrategy):
            return device
        if var.model is None or var.trainer is None:
            raise ValueError(f"{key}: incomplete model, loader or trainer binding")
        cache_type = ObjectCacheFactory.get_cache_type(strategy._args.strategy_name)
        cache_type.check_client(node)
        args = var.trainer.trainer_args
        if strategy._obj is not node or args.train_loader is not var.data_loader:
            raise UnsupportedResources(f"{key}: inconsistent strategy or loader binding")
        if device != ResourceManagerArgs.get_device(var.trainer.device) or device != ResourceManagerArgs.get_device(args.device):
            raise UnsupportedResources(f"{key}: mismatched trainer device")
        return device

    @staticmethod
    def get_memory(device):
        if device.type == "cuda":
            return torch.cuda.mem_get_info(device)
        if psutil is None:
            return None, 0
        host = psutil.virtual_memory()
        return host.available, host.total

    def initialize_memory(self, device, options):
        self.device, self.args = device, options
        budget = options.budget
        free, total = self.get_memory(device)
        self._headroom = (total - int(total * options.gc.high) if budget.headroom_mib is None
                          else int(budget.headroom_mib * _MIB))
        limit = max(0, (free or 0) - self._headroom)
        if budget.gpu_cache_mib is not None:
            limit = int(budget.gpu_cache_mib * _MIB)
        self._pressure = False
        self._next_gc = 0
        self.stats["gc"] = dict(budget_bytes=limit, cache_bytes=0, peak_cache_bytes=0,
                                evicted_bytes=0, clients=0, rounds=0, gc_calls=0)

    def can_fit(self, size):
        usage = self.stats["gc"]
        if usage["cache_bytes"] + size > usage["budget_bytes"]:
            return False
        free, _ = self.get_memory(self.device)
        return free is None or size <= max(0, free - self._headroom)

    def before_allocate(self, size):
        usage = self.stats["gc"]
        fits = self.can_fit(size)
        if not fits and usage["cache_bytes"] and size <= usage["budget_bytes"]:
            self.release_idle_models_for(size)
            fits = self.can_fit(size)
        if not fits:
            raise MemoryError(f"Cache budget exceeded for {size} bytes on {self.device}")
        usage["cache_bytes"] += size
        usage["peak_cache_bytes"] = max(usage["peak_cache_bytes"], usage["cache_bytes"])

    def release(self, size):
        self.stats["gc"]["cache_bytes"] -= size

    def release_idle_models_for(self, size):
        """Keep other idle models warm. Never trim a borrowed or reserved object."""
        usage = self.stats["gc"]
        free, _ = self.get_memory(self.device)
        shortage = 0 if free is None else self._headroom + size - free
        before = usage["cache_bytes"]
        required = max(before + size - usage["budget_bytes"], shortage)
        while (gap := required - (before - usage["cache_bytes"])) > 0:
            idle = [pool for pool in self._pools if pool.idle_count]
            if not idle:
                break
            # Smallest sufficient model, otherwise the largest available.
            sufficient = [pool for pool in idle if pool.item_bytes >= gap]
            pool = (min(sufficient, key=lambda p: p.item_bytes) if sufficient
                    else max(idle, key=lambda p: p.item_bytes))
            self.stats["evictions"] += pool.trim(pool.idle_count - 1)
        released = before - usage["cache_bytes"]
        usage["evicted_bytes"] += released
        if released and shortage > 0 and self.device.type == "cuda":
            torch.cuda.empty_cache()

    def collect(self, target=0):
        usage = self.stats["gc"]
        before = usage["cache_bytes"]
        idle = sum(pool.idle_count for pool in self._pools)
        try:
            ObjectPool.dispose_all(self._pools, lambda pool: pool.trim(target))
        finally:
            removed = idle - sum(pool.idle_count for pool in self._pools)
            usage["evicted_bytes"] += before - usage["cache_bytes"]
            self.stats["evictions"] += removed
        if removed and self.device.type == "cuda":
            torch.cuda.empty_cache()
        return removed

    def check_memory_pressure(self):
        free, total = self.get_memory(self.device)
        if not total:
            return
        policy = self.args.gc
        threshold = policy.low if self._pressure else policy.high
        self._pressure = total - free >= threshold * total
        if not self._pressure or perf_counter() < self._next_gc:
            return
        self.collect()
        if self.device.type == "cpu":
            gc.collect()
            self.stats["gc"]["gc_calls"] += 1
        self._next_gc = perf_counter() + policy.cooldown_seconds

    def begin_round(self, participants, decode=None):
        """Reject incompatible local states before any participant advances."""
        if not isinstance(participants, Sequence):
            raise TypeError("Participants must be a repeatable sequence, such as a list or tuple")
        checked = set()
        for node in participants:
            key = node.node_id
            incoming = node.node_var.model_weight
            shapes = self.resource_map.get(key, "weight_shapes")
            pair = id(incoming), id(shapes)
            if pair in checked:
                continue
            checked.add(pair)
            dtypes = self.resource_map.get(key, "weight_dtypes")
            if incoming.keys() != shapes.keys():
                names = incoming.keys() ^ shapes.keys()
                raise ValueError(f"{key}: incompatible downlink keys: {sorted(names)}")
            for name, shape in shapes.items():
                tensor = incoming[name]
                if tensor.shape != shape or tensor.dtype != dtypes[name]:
                    raise ValueError(f"{key}: incompatible downlink {name}: expected {shape} {dtypes[name]}, "
                                     f"received {tuple(tensor.shape)} {tensor.dtype}")
        self._round_start = self.stats["visits"]
        self._round = dict(session_id=self.stats["session_id"], round=self.stats["gc"]["rounds"] + 1,
                           expected=len(participants), last_client=None, policy=self.args.on_incomplete_round)
        # 只预取本轮实际选中的客户端。start 提交首端，后续由 borrow 逐个推进。
        if self.prefetch_ring is not None:
            self.prefetch_ring.start(participants, decode)

    def after_client(self):
        usage = self.stats["gc"]
        usage["clients"] += 1
        gc_options = self.args.gc
        if gc_options.policy == "adaptive" and usage["clients"] % gc_options.sample_every_clients == 0:
            self.check_memory_pressure()

    def after_round(self):
        if any(p.requires_grad != flag for p, flag in self._trainability):
            raise RuntimeError("Model signature changed during the run")
        self.check_memory_pressure()
        self.stats["gc"]["rounds"] += 1
        self._round = None

    def borrow_model(self, client_id):
        """Leaving the context returns the model or discards it on failure."""
        return self.resource_map.get(client_id, "model_pool").borrow()

    def visit(self, node, train_batches):
        """Lend a working front for one split visit and keep its CPU owner separate."""
        key, var = node.node_id, node.node_var
        template, loader = var.model, var.data_loader
        trainer = self.resource_map.get(key, "trainer")
        ring = self.prefetch_ring
        with (ring.borrow(key) if ring else self.borrow_model(key)) as model:
            if not ring:
                ResourceTrainingUtils.load_model_weights(model, var.model_weight)
            # _LoaderView 直接从节点读取数据。工作模型与数据视图只绑定到本次访问。
            try:
                var.model = model
                var.data_loader = self.resource_map.get(key, "data_loader")
                # rebuild 会替换 builder.parameters。只为借到的模型创建临时优化器，
                # 恢复状态时复制动量等张量，避免异常中断前改写上一轮已发布的状态。
                trainer.set_model(model)
                if node.strategy.train_front:
                    var.optimizer = ResourceTrainingUtils.create_optimizer(var, model, var.persistent_optimizer_state)
                trainer.set_optimizer(var.optimizer)
                train_batches()
                state = ResourceTrainingUtils.save_optimizer_state(var.optimizer) if var.optimizer else None
                weights = node.strategy.export_front()
            finally:
                # forward 和 backward 之间也可能中断，训练器不能继续持有上一端的图。
                trainer.clear_activation()
                var.optimizer = None
                trainer.set_optimizer(None)
                var.model, var.data_loader = template, loader
                trainer.set_model(template)
                model.zero_grad(set_to_none=True)
        # CUDA 同步和对象归还都成功后才写回。LoRA 只更新 A/B，冻结层保留在本端模板。
        template.load_state_dict(weights, strict=node.strategy.sync_full_state)
        var.model_weight = template.state_dict()
        var.persistent_optimizer_state = state
        self.record_visit(key)
        self.after_client()
        return weights

    def train(self, strategy, validate=None, *, transform=None):
        node = strategy._obj
        var = node.node_var
        persistent = self.resource_map.get(node.node_id, "preserve_optimizer_state")
        epochs = int(var.config_dict.get("training", {}).get("epochs", 1))

        # 环在 borrow 交接时保证当前权重已加载。同步路径由 training_scope 加载。
        # 两条路径都在主线程绑定本端的训练器和优化器，后台只准备模型与权重。
        scheduled = self.prefetch_ring is not None and self.prefetch_ring.current is not None
        visit = self.prefetch_ring.borrow(node.node_id) if scheduled else self.borrow_model(node.node_id)
        with (visit as model,
              ResourceTrainingUtils.training_scope(strategy, model, self.resource_map,
                                                    persistent=persistent, loaded=scheduled) as (trainer, optimizer)):
            weights, record = trainer.train(epochs)
            update = ResourceTrainingUtils.export_model_update(weights, var.model_weight, validate)
            if transform:
                update = transform(update)
            state = key = None
            if persistent:
                state = ResourceTrainingUtils.save_optimizer_state(optimizer)
                key = var.optimizer_state_key or ModelUtils.get_optimizer_state_key(
                    node.node_id, strategy._args.strategy_name, model, optimizer)

        # 先解绑训练器并归还模型，再发布本端结果。若下一端仍是本端，
        # 下方的 after_publish 才能读到这次更新后的 model_weight。
        var.model_weight = update
        ModelUtils.publish_optimizer_state(var, state, key)
        if persistent:
            self.resource_map.set(node.node_id, "optimizer_state", state)
        self.record_visit(node.node_id)
        return update, record

    def record_visit(self, client_id):
        self.stats["visits"] += 1
        if self._round is not None:
            self._round["last_client"] = client_id
        if self.prefetch_ring is not None and self._round is not None:
            self.prefetch_ring.after_publish()
        if self.args.diagnostics.level == "trace":
            console.info(f"[ResourceCache] node={client_id} visit={self.stats['visits']} mode={self.resource_map.mode}")

    @staticmethod
    def record_model_stats(pools, stats):
        hits = sum(pool.hits for pool in pools)
        created = sum(pool.created for pool in pools)
        requests = hits + created
        stats.update(models_created=created, hits=hits,
                     hit_rate=hits / requests if requests else None,
                     invalidations=sum(pool.invalidated for pool in pools),
                     returned=sum(pool.returned for pool in pools),
                     peak_active=max((pool.peak_active for pool in pools), default=0),
                     active_models=sum(pool.active_count for pool in pools))

    @staticmethod
    def report_stats(stats):
        console.info(f"[ResourceCache] session={stats['session_id']} source={stats['source']} "
                     f"mode={stats['effective_mode']} data={stats['data_mode']} "
                     f"clients={stats['registered_clients']} visits={stats['visits']} "
                     f"created={stats['models_created']} hits={stats['hits']} "
                     f"gc={stats['gc']['gc_calls']} peak_bytes={stats['gc']['peak_cache_bytes']}")
