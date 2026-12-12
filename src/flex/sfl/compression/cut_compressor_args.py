from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flex.ml_utils.key_value_args import KeyValueArgs


@dataclass
class CutCompressorArgs(KeyValueArgs):
    """
    " Cut compressor arguments, read from the ``cut_compression`` yaml section
    """
    method: str = "none"
    value_dtype: str = "bf16"           # none: bf16 | fp16 | fp32; eq7: fp16 | fp32
    bits: int = 8                       # quant: bits of activations and gradients
    ratio: float = 1.0                  # rand_topk: kept elements; channel: kept channels
    value_bits: int = 8                 # rand_topk / channel: bits of the kept values
    explore: float = 0.1                # rand_topk: probability mass given to non-top-k elements
    entropy_coding: bool = True         # raw-deflate the packed codes, as the frozen features are
    calibration_every: int = 5          # channel: re-score every this many epochs
    calibration_fraction: float = 0.05  # channel: share of each client's batches sent in full when re-scoring
    seed: int = 0

    def __init__(self, config_dict: dict[str, Any] | None = None, is_clone_dict=False):
        super().__init__(config_dict, is_clone_dict)
        if config_dict is not None and "cut_compression" in config_dict:
            self.set_args(config_dict["cut_compression"], is_clone_dict)

        self.method = self.get("method", "none")
        self.value_dtype = self.get("value_dtype", "bf16")
        self.bits = int(self.get("bits", 8))
        self.ratio = float(self.get("ratio", 1.0))
        self.value_bits = int(self.get("value_bits", 8))
        self.explore = float(self.get("explore", 0.1))
        self.entropy_coding = bool(self.get("entropy_coding", True))
        self.calibration_every = int(self.get("calibration_every", 5))
        self.calibration_fraction = float(self.get("calibration_fraction", 0.05))
        self.seed = int(self.get("seed", 0))
        if not 0.0 < self.ratio <= 1.0:
            raise ValueError(f"ratio must be in (0, 1], got {self.ratio}")
        if self.method == "rand_topk_eq7":
            self.value_dtype = self.get("value_dtype", "fp32")
            width = {"fp32": 32, "fp16": 16}.get(self.value_dtype)
            if width is None or self.get("value_bits") != width or self.get("entropy_coding") is not False:
                raise ValueError("rand_topk_eq7 requires matching FP32/32 or FP16/16 and entropy_coding: false")
            if not 0.0 <= self.explore <= 1.0:
                raise ValueError("rand_topk_eq7 requires explore in [0, 1]")
        return
