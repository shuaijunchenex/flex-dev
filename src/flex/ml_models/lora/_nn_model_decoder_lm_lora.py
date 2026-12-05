"""Decoder-only LLMs (Llama / Qwen / Mistral) as sequence classifiers with optional LoRA."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from .. import AbstractNNModel, NNModel, NNModelArgs
from ...ml_algorithms.lora.lora_utils import LoRAUtils
from ...ml_utils import console


DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
CLASSIFIER_PREFIXES = ("score.", "classifier.")
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def resolve_torch_dtype(name: Any) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    key = str(name or "float32").replace("torch.", "").lower()
    if key not in _DTYPES:
        raise ValueError(f"Unsupported torch_dtype {name!r}; expected one of {sorted(_DTYPES)}.")
    return _DTYPES[key]


def dtype_kwargs(dtype: torch.dtype) -> dict:
    """transformers >= 4.56 renamed from_pretrained/from_config's torch_dtype to dtype."""
    import transformers

    major, minor = (int(part) for part in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def resolve_hf_source(model_name: str, checkpoint_path: str | None = None) -> tuple[str, dict]:
    """Return the load source and from_pretrained options, preferring <repo>/../hf_models/<name>."""
    if checkpoint_path:
        path = Path(checkpoint_path)
        if not path.is_dir():
            raise FileNotFoundError(f"checkpoint_path must be a local Hugging Face model directory: {path}")
        return str(path), {"local_files_only": True}
    local_dir = Path(__file__).resolve().parents[4].parent / "hf_models" / model_name
    weights = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
    if (local_dir / "config.json").exists() and any((local_dir / name).exists() for name in weights):
        return str(local_dir), {"local_files_only": True}
    return model_name, {"cache_dir": str(local_dir)}


def build_hf_config(args: NNModelArgs, source: str, options: dict, num_labels: int):
    """Build a transformers config from args.hf_config (tests, scratch runs) or the pretrained source."""
    from transformers import AutoConfig, PretrainedConfig

    supplied = args.get("hf_config")
    if isinstance(supplied, PretrainedConfig):
        config = supplied.__class__.from_dict(supplied.to_dict())
    elif isinstance(supplied, Mapping):
        values = dict(supplied)
        config = AutoConfig.for_model(values.pop("model_type"), **values)
    elif supplied is not None:
        raise ValueError("hf_config must be a configuration dict or a transformers PretrainedConfig.")
    else:
        config = AutoConfig.from_pretrained(source, **options)
    config.num_labels = num_labels
    return config


def resolve_pad_token_id(config, args: NNModelArgs) -> int:
    """Decoder LLMs usually lack a pad token; fall back to the (first) eos token like the tokenizer does."""
    pad_id = args.get("pad_id", config.pad_token_id)
    if pad_id is None:
        eos = config.eos_token_id
        pad_id = eos[0] if isinstance(eos, (list, tuple)) else eos
    if pad_id is None:
        raise ValueError("The model has neither pad_token_id nor eos_token_id; set nn_model.pad_id.")
    return int(pad_id)


def unpack_text_inputs(input_ids, attention_mask=None):
    """Accept tensors, dicts or BatchEncoding from the GLUE collate function."""
    if isinstance(input_ids, Mapping):
        if attention_mask is None:
            attention_mask = input_ids.get("attention_mask")
        input_ids = input_ids["input_ids"]
    if not torch.is_tensor(input_ids):
        input_ids = torch.as_tensor(input_ids)
    if attention_mask is not None and not torch.is_tensor(attention_mask):
        attention_mask = torch.as_tensor(attention_mask)
    return input_ids.long(), None if attention_mask is None else attention_mask.long()


class NNModel_DecoderLMLoRA(NNModel):
    """
    Decoder-only LLM (AutoModelForSequenceClassification, last-token pooling) for GLUE-style tasks.

    One class serves every decoder family; the factory name selects the default checkpoint and
    whether LoRA is used (``*_lora``) or all parameters are fine-tuned (full-parameter FL).

    Configurable via NNModelArgs:
        - pretrained_model: str               (HF id; local copy in <repo>/../hf_models/<id> is preferred)
        - checkpoint_path: str | None         (explicit local HF model directory)
        - num_classes: int = 2
        - torch_dtype: float32 | bfloat16     (bf16 for 7B/8B; LoRA factors then follow the base dtype)
        - attn_implementation: str = "sdpa"
        - gradient_checkpointing: bool = False
        - pad_id: int | None                  (defaults to pad_token_id, else eos_token_id)
        - use_lora: bool                      (defaults to the factory name)
        - lora_r: int = 16, lora_alpha: float = 32, lora_dropout: float = 0.05
        - lora_target_modules: list[str] = [q_proj, k_proj, v_proj, o_proj]
        - merge_weights: bool = False
        - freeze_base_model: bool = True, train_classifier: bool = True   (LoRA mode only)
        - init_seed: int | None               (seeds the new head and the LoRA A factors)
        - pretrained: bool = True, hf_config: dict | None   (random init from a config, e.g. tests)
    """

    def __init__(self, lora: bool = True, pretrained_name: str = "Qwen/Qwen2.5-0.5B"):
        super().__init__()
        self._use_lora = lora
        self._pretrained_name = pretrained_name
        self.model: Optional[nn.Module] = None
        self.pad_id: Optional[int] = None
        self._lora_mode: str = "standard"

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
        if bool(args.get("gradient_checkpointing", False)):
            self.model.config.use_cache = False
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        self._lora_config = {
            "suffix_A": "lora_A",
            "suffix_B": "lora_B",
            "sp_suffix": "sp_aggregated",
            "has_non_lora_params": True,
        } if self._use_lora else None
        return self

    def _load_model(self, args: NNModelArgs) -> nn.Module:
        from transformers import AutoModelForSequenceClassification

        model_name = str(args.get("pretrained_model", self._pretrained_name))
        source, options = resolve_hf_source(model_name, args.get("checkpoint_path"))
        num_labels = int(args.get("num_classes", 2))
        dtype = resolve_torch_dtype(args.get("torch_dtype", "float32"))
        pretrained = bool(args.get("pretrained", True)) and args.get("hf_config") is None

        config = build_hf_config(args, source, options, num_labels)
        self.pad_id = resolve_pad_token_id(config, args)
        config.pad_token_id = self.pad_id
        config._attn_implementation = str(args.get("attn_implementation", "sdpa"))

        if not pretrained:
            return AutoModelForSequenceClassification.from_config(config, **dtype_kwargs(dtype))
        console.info(f"[DecoderLM] Loading {source} ({dtype}, {num_labels} labels)")
        return AutoModelForSequenceClassification.from_pretrained(
            source, config=config, **dtype_kwargs(dtype), **options,
        )

    def _insert_adapters(self, args: NNModelArgs) -> None:
        rank_ratio = float(args.get("rank_ratio", 1))
        base_rank = int(args.get("lora_r", 16))
        lora_r = int(max(1, round(base_rank * rank_ratio)))
        if base_rank == 1 and rank_ratio != 1.0:
            console.warn(
                f"[DecoderLM LoRA] rank_ratio={rank_ratio} is configured but base lora_r=1, "
                f"effective rank will always be 1 regardless of rank_ratio."
            )
        targets = args.get("lora_target_modules") or list(DEFAULT_TARGET_MODULES)
        LoRAUtils.replace_with_lora_linear_embedding(
            self.model.model,
            lora_r=lora_r,
            lora_alpha=float(args.get("lora_alpha", 32)),
            lora_dropout=float(args.get("lora_dropout", 0.05)),
            merge_weights=bool(args.get("merge_weights", False)),
            target_module_names=list(targets),
            replace_embedding=False,
        )
        if bool(args.get("freeze_base_model", True)):
            train_classifier = bool(args.get("train_classifier", True))
            for name, param in self.model.named_parameters():
                is_lora = name.endswith((".lora_A", ".lora_B"))
                is_head = train_classifier and name.startswith(CLASSIFIER_PREFIXES)
                param.requires_grad = is_lora or is_head

    # override
    def forward(self, input_ids, attention_mask=None, **kwargs: Any) -> torch.Tensor:
        input_ids, attention_mask = unpack_text_inputs(input_ids, attention_mask)
        if attention_mask is None:
            attention_mask = (input_ids != int(self.pad_id)).long()
        return self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs).logits

    def set_lora_mode(self, mode: str):
        if mode not in ("standard", "lora_only", "lora_disabled", "scaling"):
            raise ValueError(f"Unsupported lora_mode: {mode}")
        self._lora_mode = mode
        for m in self.model.modules():
            if hasattr(m, "lora_mode"):
                m.lora_mode = mode
