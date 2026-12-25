from __future__ import annotations

import math

import numpy as np
import torch

from ..cut_compressor_abc import AbstractCutCompressor, CutPayload


class CutCompressor_Channel(AbstractCutCompressor):
    """
    " Server-scored channel selection in the style of ICS (Kim et al., JSAC 2026).

    The server scores channel ``c`` by ``|mean_spatial(dL/dA_c) * mean_spatial(A_c)|`` (a
    Grad-CAM weight times the channel activation, from the loss gradient), averages per class
    and then over classes (class balanced), and every client keeps the top ``ratio`` channels.
    Dropped channels cannot be scored from sparse uploads, so the server re-scores from full
    activations: the very first batch, and the first ``calibration_fraction`` of each client's
    batches every ``calibration_every`` epochs. Those full uploads are charged as calibration,
    and each new channel set costs one bitmap on the downlink before a client uses it.
    """

    def __init__(self, args=None):
        super().__init__(args)
        self.importance: torch.Tensor | None = None
        self._version = 0
        self._sent: dict[str, int] = {}
        self._scores: dict[int, list[torch.Tensor]] = {}
        return

    def _calibrating(self) -> bool:
        if self.importance is None:
            return True
        if (self._epoch - 1) % self.args.calibration_every != 0:
            return False
        return self._batch_index < math.ceil(self.args.calibration_fraction * self._batches)

    def _channel_mask(self, activation: torch.Tensor) -> torch.Tensor:
        channels = activation.shape[1]
        keep = max(1, math.ceil(self.args.ratio * channels))
        chosen = self.importance.to(activation.device).topk(keep).indices
        selected = torch.zeros(channels, dtype=torch.bool, device=activation.device)
        selected[chosen] = True
        shape = [1, channels] + [1] * (activation.dim() - 2)
        return selected.view(shape).expand_as(activation)

    # override
    def _do_compress(self, activation, labels):
        if self._calibrating():
            recon = activation.to(torch.bfloat16).float()
            return recon, CutPayload(up_bytes=self._dense_bytes(activation, 2), calibration=True,
                                     activation=activation)
        mask = self._channel_mask(activation)
        recon, codes, meta = self._quantize(activation, self.args.value_bits, mask)
        mask_down = 0
        if self._sent.get(self._client_id) != self._version:
            self._sent[self._client_id] = self._version
            mask_down = math.ceil(activation.shape[1] / 8)
        return recon, CutPayload(up_bytes=self._coded_bytes(codes, self.args.value_bits, mask), up_meta=meta,
                                 mask=mask, mask_down=mask_down)

    # override
    def _do_compress_grad(self, grad, payload: CutPayload):
        if payload.calibration:
            payload.down_bytes = self._dense_bytes(grad, 2)
            return grad.to(torch.bfloat16).float()
        recon, codes, meta = self._quantize(grad, self.args.value_bits, payload.mask)
        payload.down_bytes = self._coded_bytes(codes, self.args.value_bits, payload.mask)
        payload.down_meta = meta
        return recon

    # override
    def observe(self, payload: CutPayload, labels: torch.Tensor) -> None:
        if not payload.calibration or payload.grad is None:
            return
        a, g = payload.activation.float(), payload.grad.float()
        dims = tuple(range(2, a.dim()))
        score = (g.mean(dims) * a.mean(dims)).abs() if dims else (g * a).abs()
        for label in labels.unique().tolist():
            rows = score[labels == label]
            total, count = self._scores.get(int(label), (torch.zeros(score.shape[1]), 0))
            self._scores[int(label)] = (total + rows.sum(0).cpu(), count + rows.shape[0])
        updated = torch.stack([total / count for total, count in self._scores.values()]).mean(0)
        if self.importance is None or not np.array_equal(self._top(updated), self._top(self.importance)):
            self._version += 1
        self.importance = updated
        payload.activation = None
        return

    def _top(self, importance: torch.Tensor) -> np.ndarray:
        keep = max(1, math.ceil(self.args.ratio * len(importance)))
        return np.sort(importance.topk(keep).indices.numpy())

    def begin_batch(self, epoch, batch_index, batches, client_id=""):
        # A new calibration window starts from fresh scores.
        if epoch != self._epoch and (epoch - 1) % self.args.calibration_every == 0:
            self._scores = {}
        return super().begin_batch(epoch, batch_index, batches, client_id)

    @property
    def kept_channels(self) -> np.ndarray | None:
        return None if self.importance is None else self._top(self.importance)
