"""Select a cache from the active client strategy and the prepared model."""
from . import object_caches as caches
from .resource_manager_args import UnsupportedResources


class ObjectCacheFactory:
    _types = {
        "fedavg": caches.ObjectCache_FullModel,
        "fedit": caches.ObjectCache_LoRA,
        "rbla": caches.ObjectCache_LoRA,
        "sp": caches.ObjectCache_LoRA,
        "flora": caches.ObjectCache_LoRA,
        "ffa_lora": caches.ObjectCache_LoRAFixedA,
        "sfl_vision": caches.ObjectCache_FrontModel,
        "sfl_vision_lora": caches.ObjectCache_FrontLoRA,
        "sfl_vision_local": caches.ObjectCache_FrontModelWithAux,
        "sfl_frozen_feature": caches.ObjectCache_FrozenEncoder,
        "sfl_raw_image": caches.ObjectCache_ImageData,
        "massive": caches.ObjectCache_TextData,
        "goemotions": caches.ObjectCache_TextData,
    }

    def __init__(self):
        self._overrides = {}

    def register(self, algorithm, factory):
        self._overrides[algorithm.lower()] = factory
        return self

    def has_override(self, algorithm):
        return algorithm.lower() in self._overrides

    @staticmethod
    def get_algorithm_name(node, requested="auto"):
        name = node.strategy._args.strategy_name.lower()
        if name == "fedavg" and getattr(node.node_var.model, "lora_config", None):
            name = "fedit"
        if requested not in ("auto", name):
            raise ValueError(f"{node.node_id}: cache algorithm {requested!r} conflicts with {name!r}")
        return name

    @classmethod
    def get_cache_type(cls, algorithm):
        # 手动注册的新策略沿用完整模型的训练约定。
        return cls._types.get(algorithm.lower(), caches.ObjectCache_FullModel)

    @classmethod
    def create(cls, algorithm_name):
        cache_type = cls._types.get(algorithm_name.lower())
        if cache_type is None:
            raise UnsupportedResources(f"No cache registered for {algorithm_name}")
        return cache_type()

    def create_for_clients(self, algorithm, nodes):
        algorithm = algorithm.lower()
        create = self._overrides.get(algorithm)
        if create is None:
            return self.create(algorithm)
        custom = create(nodes)
        cache_type = self.get_cache_type(algorithm)
        if isinstance(custom, cache_type):
            return custom
        # A plain ObjectCache contributes extra keys while retaining the training policy.
        cache = cache_type()
        cache.register_resources(custom)
        return cache
