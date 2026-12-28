"""Two-hidden-layer MLP with a fixed post-ReLU fc1 cut and optional LoRA."""
from __future__ import annotations

import math

import torch
from torch import nn

from flex.ml_algorithms.lora import MSLoRALinear
from flex.ml_models.nn_model import NNModel
from flex.ml_models.nn_model_args import NNModelArgs


class _MLPFront(nn.Module):
    def __init__(self, fc1: nn.Linear, lora_config: dict | None):
        super().__init__()
        self._fc1 = fc1
        self.lora_config = lora_config

    @staticmethod
    def compute(fc1: nn.Linear, inputs: torch.Tensor) -> torch.Tensor:
        return torch.relu(fc1(torch.flatten(inputs, start_dim=1)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.compute(self._fc1, inputs)


class _MLPRear(nn.Module):
    def __init__(self, fc2: nn.Linear, fc3: nn.Linear, lora_config: dict | None):
        super().__init__()
        self._fc2 = fc2
        self._fc3 = fc3
        self.lora_config = lora_config

    @property
    def head(self) -> nn.Linear:
        return self._fc3

    def adapter_keys(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.named_parameters() if name.endswith((".lora_A", ".lora_B")))

    @staticmethod
    def compute(fc2: nn.Linear, fc3: nn.Linear, features: torch.Tensor) -> torch.Tensor:
        return fc3(torch.relu(fc2(features)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.compute(self._fc2, self._fc3, features)


class NNModel_SplitMLP(NNModel):
    """Keep the same fc1/fc2/fc3 parameter names in full and split models."""

    def create_model(self, args: NNModelArgs):
        super().create_model(args)
        self.part = args.get("part", "full")
        if self.part not in ("front", "rear", "full"):
            raise ValueError(f"Expected part front/rear/full, got {self.part!r}")
        if args.get("split_cut", "fc1") != "fc1" or args.get("cut_after", "fc1") != "fc1":
            raise ValueError("Split MLP supports only the post-ReLU fc1 cut")

        input_dim = int(args.get("input_dim", 784))
        hidden_dim = int(args.get("hidden_dim", 200))
        num_classes = int(args.get("num_classes", args.get("output_dim", 10)))
        if min(input_dim, hidden_dim, num_classes) <= 0:
            raise ValueError("Split MLP dimensions must be positive")

        self.use_lora = bool(args.get("use_lora", args.model_type == "sfl_mlp_lora"))
        init_seed = args.get("init_seed")
        if init_seed is None:
            fc1, fc2, fc3 = self._make_layers(args, input_dim, hidden_dim, num_classes, self.part)
        else:
            # Generate the full initialization in the same order for independently built parts.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(init_seed))
                fc1, fc2, fc3 = self._make_layers(args, input_dim, hidden_dim, num_classes, "full")
        self._fc1 = fc1 if self.part != "rear" else None
        self._fc2 = fc2 if self.part != "front" else None
        self._fc3 = fc3 if self.part != "front" else None
        if self._fc3 is not None:
            self._fc3.requires_grad_(bool(args.get("train_head", True)))
        self._lora_config = self._make_lora_config(self.part)
        return self.train(self.training)

    def _make_layers(self, args: NNModelArgs, input_dim: int, hidden_dim: int, num_classes: int, part: str):
        fc1 = nn.Linear(input_dim, hidden_dim) if part != "rear" else None
        fc2 = nn.Linear(hidden_dim, hidden_dim) if part != "front" else None
        fc3 = nn.Linear(hidden_dim, num_classes) if part != "front" else None
        if self.use_lora:
            rank = args.get("lora_r", args.get("lora_rank", 8))
            if fc1 is not None:
                front_rank = int(args.get("front_rank", rank))
                front_alpha = float(args.get("front_alpha|lora_alpha", 2.0 * front_rank))
                fc1 = self._lora_linear(fc1, front_rank, front_alpha)
            if fc2 is not None:
                rear_rank = int(args.get("rear_rank", rank))
                rear_alpha = float(args.get("rear_alpha|lora_alpha", 2.0 * rear_rank))
                fc2 = self._lora_linear(fc2, rear_rank, rear_alpha)
        return fc1, fc2, fc3

    def _make_lora_config(self, part: str) -> dict | None:
        if not self.use_lora:
            return None
        return {
            "suffix_A": "lora_A",
            "suffix_B": "lora_B",
            "sp_suffix": "sp_aggregated",
            "has_non_lora_params": part != "front" and any(p.requires_grad for p in self.head.parameters()),
        }

    @property
    def head(self) -> nn.Linear:
        if self._fc3 is None:
            raise AttributeError("Front-only Split MLP has no head")
        return self._fc3

    @staticmethod
    def _lora_linear(base: nn.Linear, rank: int, alpha: float) -> nn.Linear:
        if rank < 0:
            raise ValueError("Split MLP LoRA ranks must be nonnegative")
        if rank == 0:
            return base.requires_grad_(False)
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Split MLP LoRA alpha must be positive and finite")
        layer = MSLoRALinear(base.in_features, base.out_features, r=rank, lora_alpha=alpha, merge_weights=False)
        with torch.no_grad():
            layer.weight.copy_(base.weight)
            layer.bias.copy_(base.bias)
        layer.bias.requires_grad_(False)
        return layer

    def forward_front(self, inputs: torch.Tensor) -> torch.Tensor:
        if self._fc1 is None:
            raise ValueError("Rear-only Split MLP has no front")
        return _MLPFront.compute(self._fc1, inputs)

    def forward_rear(self, features: torch.Tensor) -> torch.Tensor:
        if self._fc2 is None or self._fc3 is None:
            raise ValueError("Front-only Split MLP has no rear")
        return _MLPRear.compute(self._fc2, self._fc3, features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.part == "front":
            return self.forward_front(inputs)
        if self.part == "rear":
            return self.forward_rear(inputs)
        return self.forward_rear(self.forward_front(inputs))

    def split(self, cut: str | None = None) -> tuple[nn.Module, nn.Module]:
        if self.part != "full" or cut not in (None, "fc1"):
            raise ValueError("split() needs a full Split MLP at the post-ReLU fc1 cut")
        front = _MLPFront(self._fc1, self._make_lora_config("front"))
        rear = _MLPRear(self._fc2, self._fc3, self._make_lora_config("rear"))
        return front.train(self.training), rear.train(self.training)

    def adapter_keys(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.named_parameters() if name.endswith((".lora_A", ".lora_B")))
