"""Floating-point messages in the single-process simulator."""
from __future__ import annotations

from collections.abc import Mapping

import torch


class TensorWire:
    """Apply the wire representation only to the floating tensors being sent.

    The receiver computes in its original dtype. Integral buffers and excluded
    state entries stay exact, and sender storage is never modified in place.
    """

    def __init__(self, wire_dtype: str | None = None):
        if wire_dtype not in (None, "fp16"):
            raise ValueError(f"Unsupported wire_dtype: {wire_dtype!r}. Omit it or use fp16.")
        self.dtype = torch.float16 if wire_dtype == "fp16" else None

    def encode(self, value: torch.Tensor) -> torch.Tensor:
        if self.dtype is not None and value.is_floating_point():
            return value.to(self.dtype)
        return value

    def roundtrip(self, value: torch.Tensor) -> torch.Tensor:
        return self.encode(value).to(value.dtype)

    def roundtrip_state(self, state: Mapping, keys=None) -> dict:
        received = dict(state)
        for key in state if keys is None else keys:
            received[key] = self.roundtrip(state[key])
        return received

    def state_bytes(self, state: Mapping, keys=None) -> int:
        # Avoid repeating the encoding just to measure a restored state.
        total = 0
        for key in state if keys is None else keys:
            value = state[key]
            width = 2 if self.dtype == torch.float16 and value.is_floating_point() else value.element_size()
            total += value.numel() * width
        return total
