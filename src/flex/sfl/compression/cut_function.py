from __future__ import annotations

import torch

from .cut_compressor_abc import AbstractCutCompressor, CutPayload


class CutCompressionFunction(torch.autograd.Function):
    """
    " The cut as an autograd op: forward sends the compressed activation, backward sends the
    " compressed gradient. Use ``CutCompressionFunction.cut(activation, compressor, labels)``.
    """

    @staticmethod
    def forward(ctx, activation, compressor: AbstractCutCompressor, labels, box: list):
        out, payload = compressor.compress(activation, labels)
        box.append(payload)
        ctx.compressor, ctx.payload = compressor, payload
        return out

    @staticmethod
    def backward(ctx, grad):
        return ctx.compressor.compress_grad(grad, ctx.payload), None, None, None

    @staticmethod
    def cut(activation: torch.Tensor, compressor: AbstractCutCompressor,
            labels: torch.Tensor | None = None) -> tuple[torch.Tensor, CutPayload]:
        """
        " Return ``(server-side activation, payload)``; the payload's downlink bytes are filled
        " when the backward pass reaches the cut
        """
        box: list[CutPayload] = []
        if not activation.requires_grad:
            out, payload = compressor.compress(activation, labels)
            return out, payload
        out = CutCompressionFunction.apply(activation, compressor, labels, box)
        return out, box[0]
