"""MLP for the MNIST family (MNIST / FMNIST / KMNIST / QMNIST / EMNIST) with optional LoRA."""
from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn

from .. import AbstractNNModel, NNModel, NNModelArgs
from ._small_lora_common import freeze_for_lora, load_base_checkpoint, lora_config, make_linear


class NNModel_MnistLoRAMLP(NNModel):
    """
    input -> hidden_dims[0] -> ... -> hidden_dims[-1] -> num_classes, ReLU between layers.

    With LoRA (``mnist_lora_mlp``) every hidden layer is an MSLoRALinear whose rank is
    round(lora_r * rank_ratio), capped at min(in, out) so that rank truncation really binds.
    The head stays a dense trainable layer unless ``lora_head`` is set. Base weights and
    biases are frozen; ``checkpoint_path`` loads a pretrained base, e.g. one trained centrally
    with ``mnist_mlp`` (same parameter names, no LoRA).

    Configurable via NNModelArgs:
        - in_channels: int = 1, input_size: int = 28, input_dim: int = in_channels * input_size**2
        - hidden_dims: list[int] = [256, 256]
        - num_classes: int = 10
        - lora_r: int = 16, lora_alpha: float = 2 * lora_r, lora_dropout: float = 0.0
        - lora_head: bool = False, train_head: bool = True, train_bias: bool = False
        - checkpoint_path: str | None, checkpoint_load_head: bool = True
        - init_seed: int | None
    """

    def __init__(self, lora: bool = True):
        super().__init__()
        self._use_lora = lora

    # override
    def create_model(self, args: NNModelArgs) -> AbstractNNModel:
        super().create_model(args)
        self._use_lora = bool(args.get("use_lora", self._use_lora))
        input_dim = int(args.get("input_dim") or int(args.in_channels) * int(args.input_size) ** 2)
        hidden_dims = [int(d) for d in args.get("hidden_dims", [256, 256])]
        num_classes = int(args.num_classes)
        if min([input_dim, num_classes, *hidden_dims]) <= 0:
            raise ValueError("MNIST MLP dimensions must be positive.")

        seed = args.get("init_seed|initialization_seed")
        with torch.random.fork_rng(devices=[]) if seed is not None else nullcontext():
            if seed is not None:
                torch.random.default_generator.manual_seed(int(seed))
            dims = [input_dim, *hidden_dims]
            self.layers = nn.ModuleList(
                make_linear(args, d_in, d_out, self._use_lora) for d_in, d_out in zip(dims[:-1], dims[1:])
            )
            lora_head = self._use_lora and bool(args.get("lora_head", False))
            self.head = make_linear(args, dims[-1], num_classes, lora_head)

        load_base_checkpoint(self, args)
        if self._use_lora:
            freeze_for_lora(self, args)
        self._lora_config = lora_config(self) if self._use_lora else None
        return self

    # override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, start_dim=1)
        for layer in self.layers:
            x = torch.relu(layer(x))
        return self.head(x)
