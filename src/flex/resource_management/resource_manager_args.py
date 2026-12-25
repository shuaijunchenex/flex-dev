"""Read the merged FLEX configuration once, before preparing any resources."""
from math import isfinite
from types import SimpleNamespace

import torch

from ..ml_utils import KeyValueArgs


class UnsupportedResources(ValueError):
    """The requested resources cannot be shared by this runner."""


class ResourceManagerArgs(KeyValueArgs):
    def __init__(self, config_dict=None, *, injected=False):
        general = (config_dict or {}).get("general") or {}
        flags = general.get("train_optimization") or {}
        self.enabled = flags.get("resource_cache", injected)
        raw = general.get("resource_cache_options", {})
        settings = self.get_section(raw, algorithm="auto", model_mode="auto", data_mode="existing",
                                    fallback="legacy", prefetch=False, on_incomplete_round="warn",
                                    budget={}, gc={}, diagnostics={})
        super().__init__(raw)
        self.algorithm = settings.algorithm
        self.model_mode = settings.model_mode
        self.data_mode = settings.data_mode
        self.fallback = settings.fallback
        self.prefetch = settings.prefetch
        self.on_incomplete_round = settings.on_incomplete_round
        self.budget = self.get_section(settings.budget, gpu_cache_mib=None, headroom_mib=None,
                                       max_idle_per_pool=1, max_live_per_pool=1)
        self.gc = self.get_section(settings.gc, policy="adaptive", sample_every_clients=8,
                                   high=.85, low=.70, cooldown_seconds=30)
        self.diagnostics = self.get_section(settings.diagnostics, level="summary", validate_bindings=True)
        self.check_args()

    @classmethod
    def from_options(cls, options):
        return cls({"general": {"resource_cache_options": options}}, injected=True)

    @staticmethod
    def get_section(raw, **defaults):
        if not isinstance(raw, dict) or raw.keys() - defaults.keys():
            raise ValueError(f"Invalid cache settings: {raw!r}")
        return SimpleNamespace(**(defaults | raw))

    @staticmethod
    def get_device(value):
        device = torch.device(value or "cpu")
        return torch.device("cuda:0") if device == torch.device("cuda") else device

    @staticmethod
    def is_nonnegative(value):
        return type(value) in (int, float) and isfinite(value) and value >= 0

    def check_args(self):
        if type(self.enabled) is not bool:
            raise ValueError("general.train_optimization.resource_cache must be a boolean")
        if type(self.prefetch) is not bool:
            raise ValueError("resource_cache_options.prefetch must be a boolean")
        if self.on_incomplete_round not in ("warn", "error"):
            raise ValueError("on_incomplete_round must be 'warn' or 'error'")
        if not isinstance(self.algorithm, str) or not self.algorithm.strip():
            raise ValueError("Invalid cache algorithm")
        self.algorithm = self.algorithm.lower()
        if self.model_mode not in ("auto", "resident", "pooled"):
            raise ValueError("Invalid model_mode")
        if self.data_mode not in ("existing", "gpu_uint8") or self.fallback not in ("legacy", "error"):
            raise ValueError("Invalid data_mode or fallback")

        idle, live = self.budget.max_idle_per_pool, self.budget.max_live_per_pool
        if type(idle) is not int or type(live) is not int or not (0 <= idle <= live and live > 0):
            raise ValueError("Invalid pool capacity")
        for value in (self.budget.gpu_cache_mib, self.budget.headroom_mib):
            if value is not None and not self.is_nonnegative(value):
                raise ValueError("Invalid cache budget")
        gc = self.gc
        if gc.policy not in ("adaptive", "round") or type(gc.sample_every_clients) is not int or gc.sample_every_clients < 1:
            raise ValueError("Invalid GC policy or sampling interval")
        if not all(map(self.is_nonnegative, (gc.low, gc.high, gc.cooldown_seconds))) or not 0 < gc.low < gc.high < 1:
            raise ValueError("Invalid GC thresholds or cooldown")
        if self.diagnostics.level not in ("off", "summary", "trace") or type(self.diagnostics.validate_bindings) is not bool:
            raise ValueError("Invalid resource cache diagnostics")

    def check_role(self, general):
        if (general.get("train_optimization") or {}).get("resource_cache", True) is not True:
            raise ValueError("Conflicting role resource_cache settings")
        other = general.get("resource_cache_options", self.key_value_dict)
        if other == self.key_value_dict:
            return
        role = self.from_options(other)
        fields = ("algorithm", "model_mode", "data_mode", "fallback", "prefetch",
                  "on_incomplete_round", "budget", "gc", "diagnostics")
        if any(getattr(self, key) != getattr(role, key) for key in fields):
            raise ValueError("Conflicting role resource_cache_options")
