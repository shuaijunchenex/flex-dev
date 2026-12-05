from __future__ import annotations

from ..cut_compressor_abc import AbstractCutCompressor, CutPayload


class CutCompressor_Quant(AbstractCutCompressor):
    """
    " Per-channel uniform quantization of activations and gradients, ranges per batch
    """

    # override
    def _do_compress(self, activation, labels):
        recon, codes, meta = self._quantize(activation, self.args.bits)
        return recon, CutPayload(up_bytes=self._coded_bytes(codes, self.args.bits), up_meta=meta)

    # override
    def _do_compress_grad(self, grad, payload: CutPayload):
        recon, codes, meta = self._quantize(grad, self.args.bits)
        payload.down_bytes = self._coded_bytes(codes, self.args.bits)
        payload.down_meta = meta
        return recon
