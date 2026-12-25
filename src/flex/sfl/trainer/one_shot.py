"""Server training after the one-time feature (F) or image (R) upload."""
from abc import abstractmethod

import torch

from .sfl_trainer_abc import AbstractSflTrainer


class OneShotUploadTrainer(AbstractSflTrainer):
    """Train on the cached payload and evaluate without a second upload."""

    @abstractmethod
    def _forward(self, idx: torch.Tensor, train: bool = False) -> torch.Tensor:
        """Produce logits from the cached rows, using training-only views when requested."""

    def _train_epoch(self, epoch: int):
        self.model.train()
        self.head.train()
        for idx in self._batches(self.data.indices("train"), self.args.batch_size, shuffle=True):
            with self._autocast():
                loss = self._loss(self._forward(idx, train=True), idx)
            self._step(loss, self.optimizer)
        return

    def _eval_logits(self, idx, split, epoch):
        self.model.eval()
        self.head.eval()
        out = []
        for batch in self._batches(idx, self.args.eval_batch_size, shuffle=False):
            with self._autocast():
                out.append(self._forward(batch).float())
        return torch.cat(out)
