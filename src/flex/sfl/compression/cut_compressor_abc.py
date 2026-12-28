from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math

import numpy as np
import torch

from flex.ml_utils.communication.codec.bit_packer import BitPacker
from .cut_compressor_args import CutCompressorArgs


@dataclass
class CutPayload:
    """
    " What one minibatch sent across the cut, and what it cost.

    Byte arrays are per sample; ``*_meta`` is per-batch side information (ranges) and
    ``mask_down`` is a channel-selection message the server had to send first.
    """
    up_bytes: np.ndarray
    up_meta: int = 0
    mask: torch.Tensor | None = None
    calibration: bool = False
    down_bytes: np.ndarray | None = None
    down_meta: int = 0
    mask_down: int = 0
    activation: torch.Tensor | None = None
    grad: torch.Tensor | None = None
    extra: dict = field(default_factory=dict)


class AbstractCutCompressor(ABC):
    """
    " Compression of cut activations (uplink) and cut gradients (downlink).

    ``compress`` returns what the server reconstructs and a ``CutPayload``; ``compress_grad``
    returns what the client reconstructs and fills the payload's downlink bytes. Gradients of
    sparsifying methods reuse the uplink mask, so their indices are not sent again.
    """

    def __init__(self, args: CutCompressorArgs | None = None):
        self.args = args if args is not None else CutCompressorArgs()
        self._generators: dict[str, torch.Generator] = {}
        self._epoch = 0
        self._batch_index = 0
        self._batches = 1
        self._client_id = ""
        return

    @property
    def name(self) -> str:
        return self.args.method

    def begin_batch(self, epoch: int, batch_index: int, batches: int, client_id: str = "") -> AbstractCutCompressor:
        """
        " Tell the compressor where in training the next minibatch is
        """
        self._epoch, self._batch_index, self._batches, self._client_id = epoch, batch_index, batches, str(client_id)
        return self

    def compress(self, activation: torch.Tensor, labels: torch.Tensor | None = None) -> tuple[torch.Tensor, CutPayload]:
        self._before_compress(activation)
        out, payload = self._do_compress(activation.detach(), labels)
        self._after_compress(payload)
        return out.to(activation.dtype), payload

    def compress_eval(self, activation: torch.Tensor) -> tuple[torch.Tensor, CutPayload]:
        """Use the historical inference behavior unless the codec specifies a separate rule."""
        return self.compress(activation)

    def compress_grad(self, grad: torch.Tensor, payload: CutPayload) -> torch.Tensor:
        out = self._do_compress_grad(grad.detach(), payload)
        if payload.calibration:
            payload.grad = grad.detach()
        return out.to(grad.dtype)

    def observe(self, payload: CutPayload, labels: torch.Tensor) -> None:
        """
        " Called by the trainer after the backward pass of every batch (stateful methods only)
        """
        return

    ########################################
    # Abstract and overridable methods

    def _before_compress(self, activation: torch.Tensor) -> None:
        return

    @abstractmethod
    def _do_compress(self, activation: torch.Tensor, labels: torch.Tensor | None) -> tuple[torch.Tensor, CutPayload]:
        pass

    @abstractmethod
    def _do_compress_grad(self, grad: torch.Tensor, payload: CutPayload) -> torch.Tensor:
        pass

    def _after_compress(self, payload: CutPayload) -> None:
        return

    ########################################
    # Shared helpers

    def _generator(self, device: torch.device) -> torch.Generator:
        key = str(device)
        if key not in self._generators:
            self._generators[key] = torch.Generator(device=device).manual_seed(self.args.seed)
        return self._generators[key]

    @staticmethod
    def _dense_bytes(x: torch.Tensor, bytes_per_value: int) -> np.ndarray:
        return np.full(x.shape[0], x[0].numel() * bytes_per_value, dtype=np.int64)

    @staticmethod
    def _quantize(x: torch.Tensor, bits: int, mask: torch.Tensor | None = None,
                  per_channel: bool = True) -> tuple[torch.Tensor, torch.Tensor, int]:
        """
        " Uniform quantization with a per-batch range (per channel or one range); only the
        " masked entries are coded. Returns ``(reconstruction, uint8 codes, range bytes)``.
        """
        x = x.float()
        keep = torch.ones_like(x, dtype=torch.bool) if mask is None else mask
        dims = [d for d in range(x.dim()) if d != 1] if per_channel and x.dim() >= 2 else list(range(x.dim()))
        big = torch.finfo(torch.float32).max
        lo = torch.where(keep, x, torch.full_like(x, big)).amin(dim=dims, keepdim=True)
        hi = torch.where(keep, x, torch.full_like(x, -big)).amax(dim=dims, keepdim=True)
        empty = lo > hi
        lo, hi = torch.where(empty, torch.zeros_like(lo), lo), torch.where(empty, torch.zeros_like(hi), hi)
        hi = torch.maximum(hi, lo + 1e-8)
        levels = 2 ** bits - 1
        codes = ((x - lo) / (hi - lo) * levels).round().clamp(0, levels)
        recon = (lo + codes / levels * (hi - lo)) * keep
        # fp16 low and high for every range that holds at least one coded value
        ranges = int((~empty).sum().item())
        return recon, codes.to(torch.uint8), 4 * ranges

    def _coded_bytes(self, codes: torch.Tensor, bits: int, mask: torch.Tensor | None = None) -> np.ndarray:
        """
        " Per-sample bytes of the (masked) codes: bit packing, then raw deflate if enabled
        """
        codes = codes.cpu().numpy().reshape(codes.shape[0], -1)
        keep = None if mask is None else mask.cpu().numpy().reshape(mask.shape[0], -1)
        out = np.empty(codes.shape[0], dtype=np.int64)
        for n in range(codes.shape[0]):
            row = codes[n] if keep is None else codes[n][keep[n]]
            packed = BitPacker.pack(row, bits)
            out[n] = BitPacker.deflate_bytes(packed) if self.args.entropy_coding else len(packed)
        return out

    @staticmethod
    def _index_bytes(kept: np.ndarray, size: int) -> np.ndarray:
        """
        " Cheaper of a bitmap and a list of indices, per sample
        """
        width = max(1, math.ceil(math.log2(size)))
        return np.minimum(math.ceil(size / 8), np.ceil(kept * width / 8)).astype(np.int64)
