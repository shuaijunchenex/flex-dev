from __future__ import annotations

import torch

from ..cut_compressor_abc import AbstractCutCompressor, CutPayload


class CutCompressor_None(AbstractCutCompressor):
    """Dense floating values. The base compressor restores the input dtype."""

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(self.args.value_dtype)
        if dtype is None:
            raise ValueError(f"value_dtype must be bf16, fp16 or fp32, got {self.args.value_dtype}")
        return x.to(dtype)

    # override
    def _do_compress(self, activation, labels):
        encoded = self._encode(activation)
        return encoded, CutPayload(up_bytes=self._dense_bytes(encoded, encoded.element_size()))

    # override
    def _do_compress_grad(self, grad, payload: CutPayload):
        encoded = self._encode(grad)
        payload.down_bytes = self._dense_bytes(encoded, encoded.element_size())
        return encoded
