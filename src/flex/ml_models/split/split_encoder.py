"""Shared encoder blocks, hidden-state payloads and adapter ownership for BERT and RoBERTa."""
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import math
import re

import torch
from torch import nn

from flex.ml_algorithms.lora.lora_utils import LoRAUtils
from ..nn_model import NNModel
from ..nn_model_args import NNModelArgs
from .text_cut_payload import TextCutPayload


class _EncoderBlocks(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        # Keep the original encoder indices on both sides of the cut.
        self.layers = nn.ModuleDict({str(index): layer for index, layer in blocks})

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if not self.layers:
            return hidden_states
        # BERT uses an additive key mask on its eager attention path.
        keep = attention_mask[:, None, None, :].to(device=hidden_states.device, dtype=hidden_states.dtype)
        mask = (1.0 - keep) * torch.finfo(hidden_states.dtype).min
        for layer in self.layers.values():
            outputs = layer(hidden_states, attention_mask=mask)
            hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs
        return hidden_states


class _EncoderFront(nn.Module):
    def __init__(self, embeddings: nn.Module, blocks: _EncoderBlocks):
        super().__init__()
        self.embeddings = embeddings
        self.blocks = blocks

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, position_ids=None) -> TextCutPayload:
        hidden_states = self.embeddings(
            input_ids=input_ids, token_type_ids=token_type_ids, position_ids=position_ids,
        )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same [batch, tokens] shape as input_ids.")
        hidden_states = self.blocks(hidden_states, attention_mask)
        return TextCutPayload(hidden_states, attention_mask)


class _EncoderRear(nn.Module):
    def __init__(self, blocks: _EncoderBlocks, head: nn.Module):
        super().__init__()
        self.blocks = blocks
        self.head = head

    def forward(self, payload: TextCutPayload) -> torch.Tensor:
        return self.head(self.blocks(payload.hidden_states, payload.attention_mask))


class SplitEncoderClassifier(NNModel):
    """Build an encoder or either of its parts with consistent parameters across cuts."""

    _pretrained_name: str
    _default_cut: int
    _default_config: dict
    _factor_suffixes = (".lora_A", ".lora_B")

    def __init__(self, lora: bool = False):
        super().__init__()
        self._use_lora = lora

    def create_model(self, args: NNModelArgs):
        super().create_model(args)
        seed = args.get("init_seed|initialization_seed")
        with torch.random.fork_rng(devices=[]) if seed is not None else nullcontext():
            if seed is not None:
                torch.random.default_generator.manual_seed(int(seed))
            return self._create_parts(args)

    def _create_parts(self, args: NNModelArgs):
        self.part = args.get("part", "full")
        if self.part not in ("front", "rear", "full"):
            raise ValueError(f"Expected part front/rear/full, got {self.part!r}.")
        source = self._load_model(args)
        self.config = source.config
        self.hidden_size = self.config.hidden_size
        self.pad_id = self.config.pad_token_id
        self.cut_after = self._parse_cut(args.get("cut_after|split_cut", self._default_cut))
        if not 0 <= self.cut_after <= self.config.num_hidden_layers:
            raise ValueError(f"cut_after must be between 0 and {self.config.num_hidden_layers}.")
        self.split_cut = f"layer{self.cut_after}"

        encoder = source.base_model
        layers = list(enumerate(encoder.encoder.layer))
        if self.part in ("front", "full"):
            self.front = _EncoderFront(encoder.embeddings, _EncoderBlocks(layers[:self.cut_after]))
        if self.part in ("rear", "full"):
            self.rear = _EncoderRear(_EncoderBlocks(layers[self.cut_after:]), self._head_from(source))

        if self._use_lora:
            self._configure_lora(args)
        else:
            if hasattr(self, "front"):
                self.front.requires_grad_(bool(args.get("front_trainable", True)))
            if hasattr(self, "rear"):
                self.head.requires_grad_(bool(args.get("train_head", True)))
        self.front_trainable = hasattr(self, "front") and any(p.requires_grad for p in self.front.parameters())
        self._set_lora_config()
        return self.train(self.training)

    @staticmethod
    def _parse_cut(cut) -> int:
        if isinstance(cut, int) and not isinstance(cut, bool):
            return cut
        match = re.fullmatch(r"(?:layer|block)?(\d+)", str(cut))
        if match is None:
            raise ValueError(f"Expected cut_after as a number of encoder blocks, got {cut!r}.")
        return int(match.group(1))

    @staticmethod
    @abstractmethod
    def _classifier_type():
        """Resolve the Transformers classifier lazily when this model is requested."""
        raise NotImplementedError

    def _load_model(self, args: NNModelArgs) -> nn.Module:
        classifier = self._classifier_type()
        config_type = classifier.config_class

        supplied_config = args.get("hf_config")
        pretrained = bool(args.get("pretrained", True))
        checkpoint = args.get("checkpoint_path")
        source = str(checkpoint or args.get("pretrained_model") or self._pretrained_name)
        source_is_local = Path(source).is_dir()
        if checkpoint is not None and not source_is_local:
            raise FileNotFoundError(f"checkpoint_path must be a local Hugging Face model directory: {source}")
        options = {
            name: args.get(name) for name in ("revision", "cache_dir", "local_files_only") if args.get(name) is not None
        }
        if source_is_local:
            options["local_files_only"] = True

        if isinstance(supplied_config, config_type):
            config = deepcopy(supplied_config)
        elif isinstance(supplied_config, Mapping):
            config = config_type.from_dict({**self._default_config, **supplied_config})
        elif supplied_config is not None:
            raise ValueError(f"hf_config must be a configuration dict or {config_type.__name__}.")
        elif pretrained or source_is_local:
            config = config_type.from_pretrained(source, **options)
        else:
            config = config_type(**self._default_config)
        num_classes = int(args.get("num_classes", config.num_labels))
        if num_classes < 1:
            raise ValueError("num_classes must be positive.")
        config.num_labels = num_classes
        # Pin the supported attention path so split and full-model masks agree.
        config._attn_implementation = "eager"
        if not pretrained:
            return classifier(config)
        return classifier.from_pretrained(
            source,
            config=config,
            use_safetensors=args.get("use_safetensors"),
            ignore_mismatched_sizes=bool(args.get("ignore_mismatched_sizes", False)),
            **options,
        )

    @staticmethod
    def _head_from(source: nn.Module) -> nn.Module:
        return source.classifier

    def _configure_lora(self, args: NNModelArgs) -> None:
        default_rank = int(args.get("lora_r|lora_rank", 8))
        front_rank = int(args.get("front_rank", default_rank))
        rear_rank = int(args.get("rear_rank", default_rank))
        if min(default_rank, front_rank, rear_rank) < 0:
            raise ValueError("LoRA ranks must be non-negative.")

        if hasattr(self, "front"):
            self.front.requires_grad_(False)
            self._insert_adapters(self.front.blocks, front_rank, "front", args)
            if not args.get("front_trainable", True):
                self.front.requires_grad_(False)
        if hasattr(self, "rear"):
            self.rear.requires_grad_(False)
            self._insert_adapters(self.rear.blocks, rear_rank, "rear", args)
            self.head.requires_grad_(bool(args.get("train_head", True)))

    def _insert_adapters(self, blocks: _EncoderBlocks, rank: int, side: str, args: NNModelArgs) -> None:
        if not rank or not blocks.layers:
            return
        alpha = float(args.get(f"{side}_alpha|lora_alpha", 2.0 * rank))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("lora_alpha must be positive and finite.")
        seed = args.get("init_seed|initialization_seed")
        with torch.random.fork_rng(devices=[]) if seed is not None else nullcontext():
            if seed is not None:
                # Same adapter initialization whether built together or in separate roles.
                torch.random.default_generator.manual_seed(int(seed) + (1 if side == "front" else 2))
            LoRAUtils.replace_with_lora_linear_embedding(
                blocks,
                lora_r=rank,
                lora_alpha=alpha,
                lora_dropout=float(args.get("lora_dropout", 0.1)),
                merge_weights=False,
                target_module_names=["query", "value"],
                replace_embedding=False,
            )
        for name, param in blocks.named_parameters():
            param.requires_grad_(name.endswith(self._factor_suffixes))

    def _set_lora_config(self) -> None:
        if self._use_lora:
            self._lora_config = {
                "suffix_A": "lora_A", "suffix_B": "lora_B", "sp_suffix": "sp_aggregated",
                "has_non_lora_params": any(
                    p.requires_grad and not name.endswith(self._factor_suffixes)
                    for name, p in self.named_parameters()
                ),
            }

    @property
    def head(self) -> nn.Module:
        return self.rear.head

    def adapter_keys(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.named_parameters() if name.endswith(self._factor_suffixes))

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self, "front") and not self.front_trainable:
            self.front.eval()
        return self

    def forward_front(self, input_ids, attention_mask=None, token_type_ids=None, position_ids=None) -> TextCutPayload:
        if not hasattr(self, "front"):
            raise ValueError("forward_front requires a front or full model.")
        if isinstance(input_ids, Mapping):
            encoded = input_ids
            input_ids = encoded["input_ids"]
            if attention_mask is None:
                attention_mask = encoded.get("attention_mask")
            if token_type_ids is None:
                token_type_ids = encoded.get("token_type_ids")
            if position_ids is None:
                position_ids = encoded.get("position_ids")
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("Expected input_ids with shape [batch, tokens].")
        return self.front(input_ids, attention_mask, token_type_ids, position_ids)

    def forward_rear(self, payload: TextCutPayload) -> torch.Tensor:
        if not hasattr(self, "rear"):
            raise ValueError("forward_rear requires a rear or full model.")
        if not isinstance(payload, TextCutPayload):
            raise TypeError("The text rear requires a TextCutPayload.")
        return self.rear(payload)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None):
        if self.part == "rear":
            return self.forward_rear(input_ids)
        payload = self.forward_front(input_ids, attention_mask, token_type_ids, position_ids)
        return payload if self.part == "front" else self.forward_rear(payload)

    def split(self, cut=None) -> tuple[SplitEncoderClassifier, SplitEncoderClassifier]:
        """Return role models sharing the full model's modules and exact state keys."""
        if self.part != "full" or (cut is not None and self._parse_cut(cut) != self.cut_after):
            raise ValueError("split() requires a full model and its configured cut.")
        return self._split_role("front"), self._split_role("rear")

    def _split_role(self, role: str) -> SplitEncoderClassifier:
        view = type(self)(lora=self._use_lora)
        view._model_args = self._model_args
        view.part = role
        view.config = self.config
        view.hidden_size = self.hidden_size
        view.pad_id = self.pad_id
        view.cut_after = self.cut_after
        view.split_cut = self.split_cut
        view.front_trainable = role == "front" and self.front_trainable
        setattr(view, role, getattr(self, role))
        view._set_lora_config()
        return view.train(self.training)
