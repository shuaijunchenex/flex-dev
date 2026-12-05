"""Pretrained Hugging Face ViT image classifier with optional LoRA (default: ViT-Ti/16, 5.7M)."""
from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .. import AbstractNNModel, NNModel, NNModelArgs
from ..lora._nn_model_decoder_lm_lora import build_hf_config, resolve_hf_source
from ...ml_algorithms.lora.lora_utils import LoRAUtils
from ...ml_utils import console

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class NNModel_HFViTLoRA(NNModel):
    """
    ViTForImageClassification loaded from an ImageNet checkpoint, with a new ``num_classes`` head.

    The default checkpoint is ViT-Ti/16 (AugReg, ImageNet-21k pretrained, ImageNet-1k fine-tuned,
    converted from timm); it ships safetensors, so it loads with any torch version. DeiT-Tiny
    (facebook/deit-tiny-patch16-224) only ships a .bin file, which transformers loads with torch >= 2.6.

    Inputs from the existing loaders (CIFAR 24/32 px, CINIC 32 px, MNIST 28 px grayscale) are
    resized on the device to ``image_size`` and grayscale is repeated to RGB, so no loader changes
    are needed. Pass the loader's normalization as ``input_mean``/``input_std`` to re-normalize to
    the checkpoint's statistics (``pixel_mean``/``pixel_std``, read from its preprocessor config).

    Configurable via NNModelArgs:
        - pretrained_model: str = WinKawaks/vit-tiny-patch16-224, checkpoint_path: str | None
        - num_classes: int = 10
        - image_size: int = checkpoint image size (224); e.g. 112 or 160 for 4x / 2x fewer tokens
        - input_mean / input_std: list[float] | None
        - pixel_mean / pixel_std: list[float] = checkpoint preprocessor statistics (ImageNet if absent)
        - use_lora: bool (defaults to the factory name)
        - lora_r: int = 8, lora_alpha: float = 16, lora_dropout: float = 0.0
        - lora_target_modules: list[str] = [query, value]
        - train_classifier: bool = True   (LoRA mode only; everything else is frozen)
        - init_seed: int | None           (seeds the new head and the LoRA A factors)
        - pretrained: bool = True, hf_config: dict | None   (random init from a config, e.g. tests)
    """

    def __init__(self, lora: bool = True, pretrained_name: str = "WinKawaks/vit-tiny-patch16-224"):
        super().__init__()
        self._use_lora = lora
        self._pretrained_name = pretrained_name
        self._source: tuple[str, dict] | None = None
        self.model: Optional[nn.Module] = None

    # override
    def create_model(self, args: NNModelArgs) -> AbstractNNModel:
        super().create_model(args)
        self._use_lora = bool(args.get("use_lora", self._use_lora))
        seed = args.get("init_seed|initialization_seed")
        with torch.random.fork_rng(devices=[]) if seed is not None else nullcontext():
            if seed is not None:
                torch.random.default_generator.manual_seed(int(seed))
            self.model = self._load_model(args)
            if self._use_lora:
                self._insert_adapters(args)

        self.image_size = int(args.get("image_size", self.model.config.image_size))
        self._set_normalization(args)
        self._lora_config = {
            "suffix_A": "lora_A",
            "suffix_B": "lora_B",
            "sp_suffix": "sp_aggregated",
            "has_non_lora_params": True,
        } if self._use_lora else None
        return self

    def _load_model(self, args: NNModelArgs) -> nn.Module:
        from transformers import ViTForImageClassification

        model_name = str(args.get("pretrained_model", self._pretrained_name))
        source, options = resolve_hf_source(model_name, args.get("checkpoint_path"))
        config = build_hf_config(args, source, options, int(args.get("num_classes", 10)))
        config._attn_implementation = str(args.get("attn_implementation", "sdpa"))
        if not bool(args.get("pretrained", True)) or args.get("hf_config") is not None:
            return ViTForImageClassification(config)
        self._source = (source, options)
        console.info(f"[HF ViT] Loading {source} with a new {config.num_labels}-class head")
        return ViTForImageClassification.from_pretrained(
            source, config=config, ignore_mismatched_sizes=True, **options,
        )

    def _insert_adapters(self, args: NNModelArgs) -> None:
        ratio = float(args.get("rank_ratio", 1))
        rank = int(max(1, round(int(args.get("lora_r", 8)) * ratio)))
        LoRAUtils.replace_with_lora_linear_embedding(
            self.model.vit,
            lora_r=rank,
            lora_alpha=float(args.get("lora_alpha", 16)),
            lora_dropout=float(args.get("lora_dropout", 0.0)),
            merge_weights=False,
            target_module_names=list(args.get("lora_target_modules") or ["query", "value"]),
            replace_embedding=False,
        )
        train_classifier = bool(args.get("train_classifier", True))
        for name, param in self.model.named_parameters():
            is_factor = name.endswith((".lora_A", ".lora_B"))
            param.requires_grad_(is_factor or (train_classifier and name.startswith("classifier.")))

    def _set_normalization(self, args: NNModelArgs) -> None:
        input_mean, input_std = args.get("input_mean"), args.get("input_std")
        self._renormalize = input_mean is not None and input_std is not None
        if not self._renormalize:
            return
        default_mean, default_std = self._checkpoint_pixel_stats()
        pixel_mean = args.get("pixel_mean", default_mean)
        pixel_std = args.get("pixel_std", default_std)
        channels = self.model.config.num_channels

        def as_buffer(values) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32).expand(channels).reshape(1, -1, 1, 1)

        # Non-persistent: these constants must not enter the aggregated state.
        self.register_buffer("_input_mean", as_buffer(input_mean), persistent=False)
        self.register_buffer("_input_std", as_buffer(input_std), persistent=False)
        self.register_buffer("_pixel_mean", as_buffer(pixel_mean), persistent=False)
        self.register_buffer("_pixel_std", as_buffer(pixel_std), persistent=False)

    def _checkpoint_pixel_stats(self) -> tuple[list[float], list[float]]:
        """Normalization the checkpoint was trained with (AugReg ViTs use 0.5, not ImageNet stats)."""
        if self._source is not None:
            from transformers import AutoImageProcessor

            source, options = self._source
            try:
                processor = AutoImageProcessor.from_pretrained(source, use_fast=True, **options)
                return list(processor.image_mean), list(processor.image_std)
            except (OSError, ValueError):
                console.warn(f"[HF ViT] {source} has no preprocessor config; using ImageNet statistics.")
        return list(IMAGENET_MEAN), list(IMAGENET_STD)

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        channels = self.model.config.num_channels
        if x.shape[1] == 1 and channels != 1:
            x = x.expand(-1, channels, -1, -1)
        if self._renormalize:
            x = (x * self._input_std + self._input_mean - self._pixel_mean) / self._pixel_std
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return x

    # override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        interpolate = self.image_size != self.model.config.image_size
        return self.model(pixel_values=self._prepare(x), interpolate_pos_encoding=interpolate).logits

    def set_lora_mode(self, mode: str):
        if mode not in ("standard", "lora_only", "lora_disabled", "scaling"):
            raise ValueError(f"Unsupported lora_mode: {mode}")
        for m in self.model.modules():
            if hasattr(m, "lora_mode"):
                m.lora_mode = mode
