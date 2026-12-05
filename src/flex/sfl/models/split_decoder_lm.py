"""Decoder-only LLM (Llama / Qwen / Mistral) sequence classifier for split learning, with optional LoRA."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
import math
import re

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from flex.ml_algorithms.lora.lora_utils import LoRAUtils
from flex.ml_models.lora._nn_model_decoder_lm_lora import (
    DEFAULT_TARGET_MODULES, build_hf_config, dtype_kwargs, resolve_hf_source, resolve_pad_token_id,
    resolve_torch_dtype,
)
from flex.ml_models.nn_model import NNModel
from flex.ml_models.nn_model_args import NNModelArgs

from ..cut_payload import TextCutPayload


def _causal_padding_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Additive [batch, 1, tokens, tokens] mask that hides future tokens and padded keys."""
    tokens = attention_mask.shape[1]
    device = attention_mask.device
    causal = torch.ones(tokens, tokens, dtype=torch.bool, device=device).tril()
    keep = causal[None, None] & attention_mask[:, None, None, :].bool()
    mask = torch.zeros(keep.shape, dtype=dtype, device=device)
    return mask.masked_fill(~keep, torch.finfo(dtype).min)


class _DecoderBlocks(nn.Module):
    def __init__(self, blocks, rotary_emb: nn.Module):
        super().__init__()
        # Keep the original decoder indices on both sides of the cut.
        self.layers = nn.ModuleDict({str(index): layer for index, layer in blocks})
        self.rotary_emb = rotary_emb
        self.gradient_checkpointing = False

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if not self.layers:
            return hidden_states
        batch, tokens = attention_mask.shape
        position_ids = torch.arange(tokens, device=hidden_states.device).unsqueeze(0).expand(batch, -1)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        mask = _causal_padding_mask(attention_mask, hidden_states.dtype)
        for layer in self.layers.values():
            kwargs = dict(attention_mask=mask, position_ids=position_ids, position_embeddings=position_embeddings)
            if self.gradient_checkpointing and self.training:
                outputs = checkpoint(layer, hidden_states, use_reentrant=False, **kwargs)
            else:
                outputs = layer(hidden_states, **kwargs)
            hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs
        return hidden_states


class _DecoderFront(nn.Module):
    def __init__(self, embed_tokens: nn.Module, blocks: _DecoderBlocks):
        super().__init__()
        self.embed_tokens = embed_tokens
        self.blocks = blocks

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> TextCutPayload:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same [batch, tokens] shape as input_ids.")
        hidden_states = self.blocks(self.embed_tokens(input_ids), attention_mask)
        return TextCutPayload(hidden_states, attention_mask)


class _DecoderRear(nn.Module):
    def __init__(self, blocks: _DecoderBlocks, norm: nn.Module, head: nn.Module):
        super().__init__()
        self.blocks = blocks
        self.norm = norm
        self.head = head

    def forward(self, payload: TextCutPayload) -> torch.Tensor:
        hidden_states = self.norm(self.blocks(payload.hidden_states, payload.attention_mask))
        # Pool the last attended token; works for both left and right padding.
        positions = torch.arange(payload.attention_mask.shape[1], device=hidden_states.device)
        last = (payload.attention_mask.to(hidden_states.device) * positions).argmax(dim=-1)
        pooled = hidden_states[torch.arange(hidden_states.shape[0], device=hidden_states.device), last]
        return self.head(pooled)


class NNModel_SplitDecoderLM(NNModel):
    """
    Split a decoder LLM after ``cut_after`` decoder layers: the front keeps the token embeddings and
    the first layers, the rear keeps the remaining layers, the final norm and the ``score`` head.
    Parameter names are identical in full and split models, as in the other SFL text models.
    """

    _pretrained_name = "Qwen/Qwen2.5-0.5B"
    _default_cut = 2
    _factor_suffixes = (".lora_A", ".lora_B")

    def __init__(self, lora: bool = False, pretrained_name: str | None = None):
        super().__init__()
        self._use_lora = lora
        if pretrained_name is not None:
            self._pretrained_name = pretrained_name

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

        decoder = source.model
        layers = list(enumerate(decoder.layers))
        if self.part in ("front", "full"):
            self.front = _DecoderFront(decoder.embed_tokens, _DecoderBlocks(layers[:self.cut_after], decoder.rotary_emb))
        if self.part in ("rear", "full"):
            self.rear = _DecoderRear(
                _DecoderBlocks(layers[self.cut_after:], decoder.rotary_emb), decoder.norm, source.score,
            )
        for blocks in self._blocks():
            blocks.gradient_checkpointing = bool(args.get("gradient_checkpointing", False))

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
            raise ValueError(f"Expected cut_after as a number of decoder layers, got {cut!r}.")
        return int(match.group(1))

    def _load_model(self, args: NNModelArgs) -> nn.Module:
        from transformers import AutoModelForSequenceClassification

        model_name = str(args.get("pretrained_model", self._pretrained_name))
        source, options = resolve_hf_source(model_name, args.get("checkpoint_path"))
        num_classes = int(args.get("num_classes", 2))
        if num_classes < 1:
            raise ValueError("num_classes must be positive.")
        config = build_hf_config(args, source, options, num_classes)
        config.pad_token_id = resolve_pad_token_id(config, args)
        attention = str(args.get("attn_implementation", "sdpa"))
        if attention not in ("eager", "sdpa"):
            raise ValueError("Split decoder models build an explicit 4D mask; use attn_implementation eager or sdpa.")
        config._attn_implementation = attention
        dtype = resolve_torch_dtype(args.get("torch_dtype", "float32"))
        if not bool(args.get("pretrained", True)) or args.get("hf_config") is not None:
            return AutoModelForSequenceClassification.from_config(config, **dtype_kwargs(dtype))
        return AutoModelForSequenceClassification.from_pretrained(
            source, config=config, **dtype_kwargs(dtype), **options,
        )

    def _blocks(self) -> list[_DecoderBlocks]:
        return [getattr(self, part).blocks for part in ("front", "rear") if hasattr(self, part)]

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

    def _insert_adapters(self, blocks: _DecoderBlocks, rank: int, side: str, args: NNModelArgs) -> None:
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
                blocks.layers,
                lora_r=rank,
                lora_alpha=alpha,
                lora_dropout=float(args.get("lora_dropout", 0.05)),
                merge_weights=False,
                target_module_names=list(args.get("lora_target_modules") or DEFAULT_TARGET_MODULES),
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

    def forward_front(self, input_ids, attention_mask=None) -> TextCutPayload:
        if not hasattr(self, "front"):
            raise ValueError("forward_front requires a front or full model.")
        if isinstance(input_ids, Mapping):
            if attention_mask is None:
                attention_mask = input_ids.get("attention_mask")
            input_ids = input_ids["input_ids"]
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("Expected input_ids with shape [batch, tokens].")
        return self.front(input_ids, attention_mask)

    def forward_rear(self, payload: TextCutPayload) -> torch.Tensor:
        if not hasattr(self, "rear"):
            raise ValueError("forward_rear requires a rear or full model.")
        if not isinstance(payload, TextCutPayload):
            raise TypeError("The text rear requires a TextCutPayload.")
        return self.rear(payload)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        if self.part == "rear":
            return self.forward_rear(input_ids)
        payload = self.forward_front(input_ids, attention_mask)
        return payload if self.part == "front" else self.forward_rear(payload)

    def split(self, cut=None) -> tuple[NNModel_SplitDecoderLM, NNModel_SplitDecoderLM]:
        """Return role models sharing the full model's modules and exact state keys."""
        if self.part != "full" or (cut is not None and self._parse_cut(cut) != self.cut_after):
            raise ValueError("split() requires a full model and its configured cut.")
        return self._split_role("front"), self._split_role("rear")

    def _split_role(self, role: str) -> NNModel_SplitDecoderLM:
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
