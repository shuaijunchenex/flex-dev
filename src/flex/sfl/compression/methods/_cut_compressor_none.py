from __future__ import annotations

import torch

from ..cut_compressor_abc import AbstractCutCompressor, CutPayload


class CutCompressor_None(AbstractCutCompressor):
    """
    " Dense activations and gradients in bf16 (or fp32)
    """

    def _width(self) -> int:
        if self.args.value_dtype not in ("bf16", "fp32"):
            raise ValueError(f"value_dtype must be bf16 or fp32, got {self.args.value_dtype}")
        return 2 if self.args.value_dtype == "bf16" else 4

    def _cast(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.bfloat16).float() if self._width() == 2 else x.float()

    # override
    def _do_compress(self, activation, labels):
        return self._cast(activation), CutPayload(up_bytes=self._dense_bytes(activation, self._width()))

    # override
    def _do_compress_grad(self, grad, payload: CutPayload):
        payload.down_bytes = self._dense_bytes(grad, self._width())
        return self._cast(grad)
