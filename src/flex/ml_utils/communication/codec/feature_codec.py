from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .bit_packer import BitPacker


class FeatureCodec:
    """
    " Cut-feature uplink codec of a frozen front.

    Optional 2x2 average pooling on the device, per-channel uniform quantization with a
    range the server calibrates once on clean training features and ships to the device
    (no per-sample side information), bit packing, then raw deflate. The server dequantizes
    and, for pooled features, repeats every value 2x2 to restore the shape the rear expects.
    """

    CLIP = 5e-4
    MAX_CALIBRATION_VALUES = 1 << 20

    def __init__(self, bits: int, pool: bool = False, clip: float = CLIP):
        if bits not in (1, 2, 4, 8):
            raise ValueError(f"bits must be 1, 2, 4 or 8, got {bits}")
        self.bits = bits
        self.pool = pool
        self.clip = clip
        self.lo: torch.Tensor | None = None
        self.hi: torch.Tensor | None = None
        return

    @property
    def calibrated(self) -> bool:
        return self.lo is not None

    @property
    def name(self) -> str:
        return f"b{self.bits}{'-p' if self.pool else ''}"

    def calibrate(self, features: torch.Tensor) -> FeatureCodec:
        """
        " Per-channel range at the ``clip`` and ``1 - clip`` quantiles of ``features [N, C, ...]``
        """
        flat = features.transpose(0, 1).reshape(features.shape[1], -1).float()
        if flat.shape[1] > self.MAX_CALIBRATION_VALUES:
            keep = torch.randperm(flat.shape[1], generator=torch.Generator().manual_seed(0))[: self.MAX_CALIBRATION_VALUES]
            flat = flat[:, keep]
        lo = torch.quantile(flat, self.clip, dim=1)
        hi = torch.quantile(flat, 1 - self.clip, dim=1)
        return self.with_range(lo, torch.maximum(hi, lo + 1e-6))

    def with_range(self, lo: torch.Tensor, hi: torch.Tensor) -> FeatureCodec:
        self.lo, self.hi = lo.float().cpu(), hi.float().cpu()
        return self

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """
        " uint8 codes of ``x [N, C, ...]`` (already pooled if the codec pools)
        """
        levels = 2 ** self.bits - 1
        lo, hi = self._view(self.lo, x), self._view(self.hi, x)
        scaled = (x.float() - lo) / (hi - lo) * levels
        return scaled.round().clamp(0, levels).to(torch.uint8)

    def dequantize(self, codes: torch.Tensor) -> torch.Tensor:
        levels = 2 ** self.bits - 1
        lo, hi = self._view(self.lo, codes), self._view(self.hi, codes)
        return lo + codes.float() / levels * (hi - lo)

    def transmit(self, x: torch.Tensor) -> torch.Tensor:
        """
        " What the server reconstructs from features ``x [N, ...]``
        """
        self._check()
        if self.pool:
            x = F.avg_pool2d(x.float(), 2)
        out = self.dequantize(self.quantize(x))
        if self.pool:
            out = out.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        return out

    def payload_bytes(self, sample: torch.Tensor) -> int:
        """
        " Uplink bytes of one sample's features ``sample [C, ...]``
        """
        self._check()
        x = sample.unsqueeze(0).float()
        if self.pool:
            x = F.avg_pool2d(x, 2)
        return BitPacker.deflate_bytes(BitPacker.pack(self.quantize(x).cpu().numpy(), self.bits))

    def batch_payload_bytes(self, x: torch.Tensor) -> np.ndarray:
        """
        " Exact uplink bytes of every sample in ``x [N, ...]``
        """
        self._check()
        if self.pool:
            x = F.avg_pool2d(x.float(), 2)
        codes = self.quantize(x).cpu().numpy()
        return np.array([BitPacker.deflate_bytes(BitPacker.pack(c, self.bits)) for c in codes], dtype=np.int64)

    def _check(self):
        if not self.calibrated:
            raise RuntimeError("FeatureCodec is not calibrated; call calibrate() or with_range() first")

    @staticmethod
    def _view(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return t.to(x.device).view(1, -1, *([1] * (x.dim() - 2)))
