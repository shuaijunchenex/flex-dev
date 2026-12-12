from __future__ import annotations

import torch
from torch import nn

from ...compression.cut_function import CutCompressionFunction
from flex.ml_data_process.camera_imager import CameraImager
from flex.ml_models.split.auxiliary_head import AuxiliaryHead
from ._sfl_trainer_split_round import SflTrainer_SplitRound


class SflTrainer_SplitLocal(SflTrainer_SplitRound):
    """
    " Local-loss split learning (Han et al., 2021; Mu & Shen, 2023): a trainable front that never waits for the
    " server and receives no gradient.

    The client side is the front plus an auxiliary head (``AuxiliaryHead``: pooled linear classifier, or with
    ``aux_hidden`` a hidden layer). Per minibatch a client computes the cut activation, updates its front and
    auxiliary head on the auxiliary head's loss, and uploads the activation (compressed like the trainable
    front's, labels included); the server trains the rear and head on it. Nothing comes back down except, with
    several clients, the averaged client side after every round (FedAvg of front and auxiliary head, as the
    trainable front averages its fronts). Evaluation uses front, rear and head; the auxiliary head is only for
    training.
    """

    # Compressors that choose what to send from the server's cut gradients have nothing to learn from here
    NEEDS_GRADIENTS = ("channel",)

    # override
    def _build_client_side(self) -> nn.Module:
        if self.compressor.args.method in self.NEEDS_GRADIENTS:
            raise ValueError(f"{self.compressor.args.method} compression scores channels with the server's cut "
                             "gradients; local-loss split learning receives none")
        self.model.front.eval()
        with torch.no_grad():
            channels = self.model.front(CameraImager.normalize(self.inputs[:1])).shape[1]
        self.aux = AuxiliaryHead(channels, self.data.num_classes, self.args.aux_hidden).to(self.device)
        return nn.ModuleDict({"front": self.model.front, "aux": self.aux})

    # override
    def _client_round(self, client: str, side, optimizer, epoch: int) -> int:
        idx_all = self.data.indices("train", client)
        batches = self._batches(idx_all, self.args.batch_size, shuffle=True)
        front, aux = side["front"], side["aux"]
        self.model.train_front(front)
        aux.train()
        for b, idx in enumerate(batches):
            self.compressor.begin_batch(epoch, b, len(batches), client)
            x = self.inputs[idx.to(self.device)]
            if self.augmenter is not None:
                x = self.augmenter(x)
            y = self.data.labels[idx].to(self.device)
            with self._autocast():
                z = front(CameraImager.normalize(x))
                local = self._loss(aux(z), idx)
            self._step(local, optimizer)
            # The upload is the activation the client computed; the server trains on it, no gradient goes back
            with self._autocast():
                sent, payload = CutCompressionFunction.cut(z.detach(), self.compressor, y)
                loss = self._loss(self._logits(self.model.rear(sent), idx), idx)
            self._step(loss, self.rear_optimizer)
            self.compressor.observe(payload, y)
            self._charge(client, payload, epoch)
        return len(idx_all)
