"""Load Hugging Face checkpoints for dense, LoRA and split classifiers."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ..nn_model_args import NNModelArgs
from ...ml_utils import console


DEFAULT_DECODER_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class HFModelLoader:
    """Resolve one local or remote checkpoint and construct its classifier config."""

    def __init__(self, args: NNModelArgs, default_name: str):
        self.args = args
        model_name = str(args.get("pretrained_model", default_name))
        self.source, self.options = self._resolve_source(model_name, args.get("checkpoint_path"))
        self.pretrained = bool(args.get("pretrained", True)) and args.get("hf_config") is None

    @staticmethod
    def _resolve_torch_dtype(name: Any) -> torch.dtype:
        if isinstance(name, torch.dtype):
            return name
        key = str(name or "float32").replace("torch.", "").lower()
        if key not in _DTYPES:
            raise ValueError(f"Unsupported torch_dtype {name!r}; expected one of {sorted(_DTYPES)}.")
        return _DTYPES[key]

    @staticmethod
    def _dtype_kwargs(dtype: torch.dtype) -> dict:
        """transformers >= 4.56 renamed from_pretrained/from_config's torch_dtype to dtype."""
        import transformers

        major, minor = (int(part) for part in transformers.__version__.split(".")[:2])
        return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}

    @staticmethod
    def _resolve_source(model_name: str, checkpoint_path: str | None = None) -> tuple[str, dict]:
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

    def config(self, num_labels: int):
        """Build a transformers config from args.hf_config (tests, scratch runs) or the pretrained source."""
        from transformers import AutoConfig, PretrainedConfig

        supplied = self.args.get("hf_config")
        if isinstance(supplied, PretrainedConfig):
            config = supplied.__class__.from_dict(supplied.to_dict())
        elif isinstance(supplied, Mapping):
            values = dict(supplied)
            config = AutoConfig.for_model(values.pop("model_type"), **values)
        elif supplied is not None:
            raise ValueError("hf_config must be a configuration dict or a transformers PretrainedConfig.")
        else:
            config = AutoConfig.from_pretrained(self.source, **self.options)
        config.num_labels = num_labels
        return config

    def _pad_token_id(self, config) -> int:
        """Decoder LLMs usually lack a pad token; fall back to the (first) eos token like the tokenizer does."""
        pad_id = self.args.get("pad_id", config.pad_token_id)
        if pad_id is None:
            eos = config.eos_token_id
            pad_id = eos[0] if isinstance(eos, (list, tuple)) else eos
        if pad_id is None:
            raise ValueError("The model has neither pad_token_id nor eos_token_id; set nn_model.pad_id.")
        return int(pad_id)

    def load_decoder_classifier(self, num_labels: int, attention: str) -> torch.nn.Module:
        from transformers import AutoModelForSequenceClassification

        dtype = self._resolve_torch_dtype(self.args.get("torch_dtype", "float32"))
        config = self.config(num_labels)
        config.pad_token_id = self._pad_token_id(config)
        config._attn_implementation = attention
        if not self.pretrained:
            return AutoModelForSequenceClassification.from_config(config, **self._dtype_kwargs(dtype))
        console.info(f"[DecoderLM] Loading {self.source} ({dtype}, {num_labels} labels)")
        return AutoModelForSequenceClassification.from_pretrained(
            self.source, config=config, **self._dtype_kwargs(dtype), **self.options,
        )
