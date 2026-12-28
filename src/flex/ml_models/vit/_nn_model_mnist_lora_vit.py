"""Small ViT for the MNIST family (28x28 grayscale) with optional LoRA on the attention projections."""
from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
import torch.nn.functional as F

from .. import AbstractNNModel, NNModel, NNModelArgs
from ..lora._small_lora_common import freeze_for_lora, load_base_checkpoint, lora_config, make_linear


class _Attention(nn.Module):
    def __init__(self, args: NNModelArgs, dim: int, num_heads: int, targets: set[str], use_lora: bool):
        super().__init__()
        if dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.num_heads = num_heads
        self.qkv = make_linear(args, dim, 3 * dim, use_lora and "qkv" in targets)
        self.proj = make_linear(args, dim, dim, use_lora and "proj" in targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class _MLP(nn.Module):
    def __init__(self, args: NNModelArgs, dim: int, hidden: int, targets: set[str], use_lora: bool):
        super().__init__()
        self.fc1 = make_linear(args, dim, hidden, use_lora and "fc1" in targets)
        self.fc2 = make_linear(args, hidden, dim, use_lora and "fc2" in targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, args: NNModelArgs, dim: int, num_heads: int, mlp_ratio: float, targets: set[str],
                 use_lora: bool):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(args, dim, num_heads, targets, use_lora)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(args, dim, int(dim * mlp_ratio), targets, use_lora)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class NNModel_MnistLoRAViT(NNModel):
    """
    Pre-norm ViT with a class token. Defaults: 28x28x1 input, 4x4 patches (49 tokens), width 192,
    6 blocks, 3 heads (about 2.7M parameters).

    With LoRA (``mnist_lora_vit``) the linear layers named in ``lora_target_modules``
    (qkv / proj / fc1 / fc2) become MSLoRALinear with rank round(lora_r * rank_ratio) capped at
    min(in, out); everything else except the dense head is frozen. ``checkpoint_path`` loads a
    pretrained base, e.g. one trained centrally with ``mnist_vit`` (same names, no LoRA).

    Configurable via NNModelArgs:
        - in_channels: int = 1, input_size: int = 28, patch_size: int = 4, num_classes: int = 10
        - embed_dim: int = 192, depth: int = 6, num_heads: int = 3, mlp_ratio: float = 4.0
        - lora_r: int = 16, lora_alpha: float = 2 * lora_r, lora_dropout: float = 0.0
        - lora_target_modules: list[str] = [qkv, proj]
        - train_head: bool = True, train_bias: bool = False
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
        in_channels, input_size = int(args.in_channels), int(args.input_size)
        patch_size = int(args.get("patch_size", 4))
        if input_size % patch_size:
            raise ValueError("input_size must be divisible by patch_size.")
        dim = int(args.get("embed_dim", 192))
        depth = int(args.get("depth", 6))
        num_heads = int(args.get("num_heads", 3))
        mlp_ratio = float(args.get("mlp_ratio", 4.0))
        targets = set(args.get("lora_target_modules") or ["qkv", "proj"])
        unknown = targets - {"qkv", "proj", "fc1", "fc2"}
        if unknown:
            raise ValueError(f"Unknown ViT LoRA targets: {sorted(unknown)}")

        seed = args.get("init_seed|initialization_seed")
        with torch.random.fork_rng(devices=[]) if seed is not None else nullcontext():
            if seed is not None:
                torch.random.default_generator.manual_seed(int(seed))
            self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1 + (input_size // patch_size) ** 2, dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.blocks = nn.ModuleList(
                _Block(args, dim, num_heads, mlp_ratio, targets, self._use_lora) for _ in range(depth)
            )
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, int(args.num_classes))

        load_base_checkpoint(self, args)
        if self._use_lora:
            freeze_for_lora(self, args)
        self._lora_config = lora_config(self) if self._use_lora else None
        return self

    # override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0])
