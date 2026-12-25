from __future__ import annotations

import math

import numpy as np
import torch

from ..cut_compressor_abc import AbstractCutCompressor, CutPayload


class CutCompressor_RandTopK(AbstractCutCompressor):
    """
    " Legacy fixed-weight random top-k for replay. For Equation (7), use rand_topk_eq7.

    Each sample keeps ``k = ceil(ratio * d)`` elements, drawn without replacement with
    initial weight ``(1 - explore) / k`` for each of its top-k magnitudes and ``explore / (d - k)``
    for the others. Kept values are quantized to ``value_bits`` (16 = bf16). The gradient reuses
    the mask, so the downlink carries values only.
    """

    def _keep(self, d: int) -> int:
        return max(1, math.ceil(self.args.ratio * d))

    def _mask(self, activation: torch.Tensor) -> torch.Tensor:
        flat = activation.reshape(activation.shape[0], -1)
        d = flat.shape[1]
        k = self._keep(d)
        if k >= d:
            return torch.ones_like(activation, dtype=torch.bool)
        top = flat.abs().topk(k, dim=1).indices
        explore = self.args.explore if d > k else 0.0
        weights = torch.full_like(flat, explore / (d - k), dtype=torch.float32)
        weights.scatter_(1, top, (1.0 - explore) / k)
        chosen = torch.multinomial(weights, k, replacement=False, generator=self._generator(flat.device))
        mask = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, chosen, True)
        return mask.view_as(activation)

    def _values(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, np.ndarray, int]:
        if self.args.value_bits == 16:
            recon = x.to(torch.bfloat16).float() * mask
            kept = mask.reshape(mask.shape[0], -1).sum(1).cpu().numpy()
            return recon, kept.astype(np.int64) * 2, 0
        recon, codes, meta = self._quantize(x, self.args.value_bits, mask, per_channel=False)
        return recon, self._coded_bytes(codes, self.args.value_bits, mask), meta

    # override
    def _do_compress(self, activation, labels):
        mask = self._mask(activation)
        recon, value_bytes, meta = self._values(activation, mask)
        kept = mask.reshape(mask.shape[0], -1).sum(1).cpu().numpy()
        index_bytes = self._index_bytes(kept, mask[0].numel())
        return recon, CutPayload(up_bytes=value_bytes + index_bytes, up_meta=meta, mask=mask)

    # override
    def _do_compress_grad(self, grad, payload: CutPayload):
        recon, value_bytes, meta = self._values(grad, payload.mask)
        payload.down_bytes, payload.down_meta = value_bytes, meta
        return recon
