"""Zheng et al., IJCAI 2023, Section 4.2. Randomize only during training."""
from __future__ import annotations

import math

import numpy as np
import torch

from flex.ml_utils.communication import TensorWire
from ..cut_compressor_abc import AbstractCutCompressor, CutPayload


class CutCompressor_RandTopKEq7(AbstractCutCompressor):
    """Floating values with a per-sample list of fixed-width coordinates."""

    def __init__(self, args):
        super().__init__(args)
        self.wire = TensorWire("fp16" if self.args.value_dtype == "fp16" else None)

    def _valid_dtype(self, x):
        return x.dtype == torch.float32 or x.dtype == self.wire.dtype

    def _transfer(self, x, mask):
        # Select in the sender's precision. A rounded tie must not change the mask.
        if self.wire.dtype is None or x.dtype == self.wire.dtype:
            return x.masked_fill(~mask, 0)
        values = self.wire.roundtrip(x.masked_select(mask))
        return torch.zeros_like(x).masked_scatter_(mask, values)

    def _keep(self, d: int) -> int:
        return math.ceil(self.args.ratio * d)

    def _mask(self, activation: torch.Tensor, *, training: bool = True) -> torch.Tensor:
        flat = activation.flatten(1)
        batch, d = flat.shape
        k = self._keep(d)
        if k == d:
            return torch.ones_like(activation, dtype=torch.bool)

        # Give equal magnitudes priority in flattened index order, even at the cutoff.
        top = flat.abs().argsort(dim=1, descending=True, stable=True)[:, :k]
        high = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, top, True)
        del top  # Release the full sorted index storage before allocating random ranks.
        if not training or self.args.explore == 0:
            return high.view_as(activation)

        generator = self._generator(flat.device)
        # Each draw chooses a group with constant probability. The top group has k
        # members, so it cannot empty before the last draw. If the other group
        # empties, all subsequent draws must come from the top group.
        outside = torch.rand((batch, k), device=flat.device, generator=generator) < self.args.explore
        if d - k < k:
            outside &= outside.cumsum(1) <= d - k
        m = outside.sum(1, keepdim=True)

        # Conditional on m, exchange a uniform m-subset from each group. Independent
        # random ranks give the two permutations without a loop over k GPU draws.
        limit = min(k, d - k)
        ranks = torch.rand(flat.shape, device=flat.device, generator=generator,
                           dtype=torch.float32 if flat.device.type == "mps" else torch.float64)
        remove = ranks.masked_fill(~high, -1).topk(limit, dim=1).indices
        insert = ranks.masked_fill(high, -1).topk(limit, dim=1).indices
        swap = torch.arange(limit, device=flat.device) < m
        high.scatter_(1, remove, ~swap)
        high.scatter_(1, insert, swap)
        return high.view_as(activation)

    def _encode(self, activation: torch.Tensor, *, training: bool) -> tuple[torch.Tensor, CutPayload]:
        if not self._valid_dtype(activation) or activation.ndim < 2 or not activation.numel():
            raise ValueError("rand_topk_eq7 requires a nonempty FP32 batch or FP16 with an FP16 wire")
        mask = self._mask(activation, training=training)
        batch, d = activation.shape[0], activation[0].numel()
        k = self._keep(d)
        # Model independently packed per-sample indices. No indices at full density.
        index_bytes = 0 if k == d else (k * (d - 1).bit_length() + 7) // 8
        payload = CutPayload(up_bytes=np.full(batch, (self.args.value_bits // 8) * k + index_bytes, dtype=np.int64),
                             mask=mask, extra={"index_bytes": batch * index_bytes})
        return self._transfer(activation, mask), payload

    def _do_compress(self, activation, labels):
        return self._encode(activation, training=True)

    def compress_eval(self, activation: torch.Tensor) -> tuple[torch.Tensor, CutPayload]:
        return self._encode(activation.detach(), training=False)

    def _do_compress_grad(self, grad: torch.Tensor, payload: CutPayload) -> torch.Tensor:
        if not self._valid_dtype(grad) or payload.mask is None or grad.shape != payload.mask.shape:
            raise ValueError("rand_topk_eq7 requires an FP32 or configured FP16 gradient matching the forward mask")
        k = self._keep(grad[0].numel())
        payload.down_bytes = np.full(grad.shape[0], (self.args.value_bits // 8) * k, dtype=np.int64)
        return self._transfer(grad, payload.mask.to(grad.device))
