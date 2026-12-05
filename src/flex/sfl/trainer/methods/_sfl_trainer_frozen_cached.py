from __future__ import annotations

import numpy as np
import torch

from ..sfl_trainer_abc import AbstractSflTrainer


class SflTrainer_FrozenCached(AbstractSflTrainer):
    """
    " Frozen front, cut features uploaded once (F).

    ``data.features`` hold the frozen front's output for every sample. With a feature codec the
    server trains on what it reconstructs and each training and validation sample is charged
    its exact payload once; without one, fp16 features are charged. Test samples follow the
    same path at inference and are not charged to training.

    With ``data.feature_views`` (multi-view F) each training sample is uploaded as the features
    of ``k`` augmented copies instead, all charged; every epoch the server trains on one view
    per sample, drawn at random. Validation and test use the features of the unaugmented image.
    """

    TRANSMIT_CHUNK = 512

    def _transmit(self, features: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
        """
        " What the server reconstructs from ``features`` and the payload bytes of every row
        """
        chunks, nbytes = [], []
        for s in range(0, len(features), self.TRANSMIT_CHUNK):
            x = features[s:s + self.TRANSMIT_CHUNK]
            if self.feature_codec is not None:
                chunks.append(self.feature_codec.transmit(x.to(self.device)).half())
                nbytes.append(self.feature_codec.batch_payload_bytes(x))
            else:
                chunks.append(x.to(self.device).half())
                nbytes.append(np.full(len(x), x[0].numel() * 2, dtype=np.int64))
        return torch.cat(chunks), np.concatenate(nbytes)

    # override
    def _before_train(self):
        if self.data.features is None:
            raise RuntimeError("frozen_cached needs data.features")
        self.inputs, nbytes = self._transmit(self.data.features)
        train, val = self.data.indices("train"), self.data.indices("val")
        self.views = None
        if self.data.feature_views is None:
            self._charge_per_sample(train, nbytes[train.numpy()], "sample")
        else:
            transmitted = [self._transmit(view) for view in self.data.feature_views]
            self.views = torch.stack([inputs for inputs, _ in transmitted])
            self._charge_per_sample(train, sum(view_bytes for _, view_bytes in transmitted), "sample")
            self.train_row = torch.full((len(self.data),), -1, dtype=torch.long)
            self.train_row[train] = torch.arange(len(train))
        self._charge_per_sample(val, nbytes[val.numpy()], "val")
        self._build_head()
        self.optimizer = self._optimizer(list(self.model.rear.parameters()) + list(self.head.parameters()))
        return

    def _forward(self, idx: torch.Tensor, train: bool = False) -> torch.Tensor:
        if train and self.views is not None:
            view = torch.randint(0, len(self.views), (len(idx),), generator=self.generator)
            z = self.views[view.to(self.device), self.train_row[idx].to(self.device)].float()
        else:
            z = self.inputs[idx.to(self.device)].float()
        return self._logits(self.model.rear(z), idx)

    # override
    def _train_epoch(self, epoch: int):
        self.model.train()
        self.head.train()
        for idx in self._batches(self.data.indices("train"), self.args.batch_size, shuffle=True):
            with self._autocast():
                loss = self._loss(self._forward(idx, train=True), idx)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        return

    # override
    def _eval_logits(self, idx, split, epoch):
        self.model.eval()
        self.head.eval()
        out = []
        for batch in self._batches(idx, self.args.eval_batch_size, shuffle=False):
            with self._autocast():
                out.append(self._forward(batch).float())
        return torch.cat(out)
