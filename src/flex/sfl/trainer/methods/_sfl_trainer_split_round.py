from __future__ import annotations

import copy

import numpy as np
import torch

from flex.fl_algorithms.aggregation.client_update import make_client_update
from flex.fl_algorithms.aggregation.fed_aggregator_args import FedAggregatorArgs
from flex.fl_algorithms.aggregation.fed_aggregator_facotry import FedAggregatorFactory
from flex.ml_utils.communication import state_bytes
from flex.ml_utils.model_utils import ModelUtils
from ...compression.cut_compressor_abc import CutPayload
from ...compression.cut_compressor_args import CutCompressorArgs
from ...compression.cut_compressor_factory import CutCompressorFactory
from ...compression.cut_function import CutCompressionFunction
from flex.ml_data_process.camera_imager import CameraImager
from flex.ml_data_process.image_augmenter import ImageAugmenter
from ..sfl_trainer_abc import AbstractSflTrainer


class SflTrainer_SplitRound(AbstractSflTrainer):
    """
    " Trainable front, cut activations and gradients compressed every round (T), SFL-V2 style.

    Each round visits the clients in a seeded order. A client trains its copy of the front on its
    own minibatches while the server updates one shared rear; every minibatch crosses the cut
    through the compressor in both directions. With several clients the fronts are averaged with
    FedAvg at the end of the round, which costs every client one upload of its front and, from the
    second round on, one download of the averaged front. With one client this is split learning:
    the front never leaves the device and its optimizer persists. Validation activations are
    uploaded at every checkpoint; test activations follow the same path at inference.
    A front with LoRA factors (SplitLoRA) trains and exchanges only its factors.
    """

    # override
    def _before_train(self):
        if self.data.images is None:
            raise RuntimeError("split_round needs data.images")
        if self.compressor is None:
            options = {"method": "none"}
            if self.args.wire_dtype:
                options["value_dtype"] = self.args.wire_dtype
            self.compressor = CutCompressorFactory.create_compressor(CutCompressorArgs(options))
        if self.wire.dtype is not None and (self.compressor.name not in ("none", "rand_topk_eq7")
                                             or self.compressor.args.value_dtype != self.args.wire_dtype):
            raise ValueError("wire_dtype: fp16 requires FP16 cut values and gradients")
        self.inputs = self.data.images.to(self.device)
        self.model.set_front_trainable()             # every front parameter, or only its LoRA factors (SplitLoRA)
        self._build_head()
        self.client_side = self._build_client_side()
        self.rear_optimizer = self._optimizer(list(self.model.rear.parameters()) + list(self.head.parameters()))
        self.clients = self.data.client_ids
        self.single = len(self.clients) == 1
        self.front_optimizer = self._optimizer(self.client_side.parameters()) if self.single else None
        self.augmenter = ImageAugmenter(self.args.seed) if self.args.augment else None
        self.aggregator = FedAggregatorFactory.create_aggregator(FedAggregatorArgs({"method": "fedavg", "device": "cpu"}))
        # Clients exchange the trainable state of their side (a dense front: all of it; a LoRA front: its factors)
        state = self.client_side.state_dict()
        trainable = ModelUtils.synchronized_state_keys(self.client_side)
        if self.wire.dtype is None:
            # Legacy studies averaged the complete state but estimated only floating-point traffic.
            self.sync_keys = list(state)
            self.sync_bytes = state_bytes(state, trainable, bytes_per_value=self.args.sync_bytes_per_value)
        else:
            # The dense front includes integer BN counters. A frozen LoRA backbone stays local.
            self.sync_keys = list(state) if all(p.requires_grad for p in self.client_side.parameters()) else trainable
            self.sync_bytes = self.wire.state_bytes(state, self.sync_keys)
        return

    def _build_client_side(self) -> torch.nn.Module:
        """
        " What a client trains, copies and synchronizes: the front
        """
        return self.model.front

    def _order(self) -> list[str]:
        if self.args.client_order == "fixed":
            return list(self.clients)
        return [self.clients[i] for i in torch.randperm(len(self.clients), generator=self.generator).tolist()]

    def _charge(self, client: str, payload: CutPayload, epoch: int) -> None:
        meter = self.byte_meter
        up_kind = "calib" if payload.calibration else "sample"
        meter.add(client, "up", up_kind, int(payload.up_bytes.sum()), epoch)
        meter.add(client, "up", "meta", payload.up_meta, epoch)
        if payload.down_bytes is not None:
            meter.add(client, "down", "calib" if payload.calibration else "grad", int(payload.down_bytes.sum()), epoch)
        meter.add(client, "down", "meta", payload.down_meta, epoch)
        meter.add(client, "down", "mask", payload.mask_down, epoch)
        return

    def _client_round(self, client: str, front, optimizer, epoch: int) -> int:
        """
        " One pass of ``client`` over its training samples with its copy of the client side (here the front)
        """
        idx_all = self.data.indices("train", client)
        batches = self._batches(idx_all, self.args.batch_size, shuffle=True)
        self.model.train_front(front)
        for b, idx in enumerate(batches):
            self.compressor.begin_batch(epoch, b, len(batches), client)
            x = self.inputs[idx.to(self.device)]
            if self.augmenter is not None:
                x = self.augmenter(x)
            y = self.data.labels[idx].to(self.device)
            with self._autocast():
                z = front(CameraImager.normalize(x))
                z, payload = CutCompressionFunction.cut(z, self.compressor, y)
                loss = self._loss(self._logits(self.model.rear(z), idx), idx)
            self._step(loss, optimizer, self.rear_optimizer)
            self.compressor.observe(payload, y)
            self._charge(client, payload, epoch)
        return len(idx_all)

    # override
    def _train_epoch(self, epoch: int):
        self.model.train_rear()
        self.head.train()
        if self.single:
            self._client_round(self.clients[0], self.client_side, self.front_optimizer, epoch)
            return
        updates = []
        broadcast = None
        if epoch > 1 and self.wire.dtype is not None:
            broadcast = self.wire.roundtrip_state(self.client_side.state_dict(), self.sync_keys)
        for client in self._order():
            if epoch > 1:
                self.byte_meter.add(client, "down", "sync", self.sync_bytes, epoch)
            side = copy.deepcopy(self.client_side)
            if broadcast is not None:
                side.load_state_dict(broadcast)
            n = self._client_round(client, side, self._optimizer(side.parameters()), epoch)
            self.byte_meter.add(client, "up", "sync", self.sync_bytes, epoch)
            state = side.state_dict()
            weights = {k: state[k].detach().cpu() for k in self.sync_keys}
            if self.wire.dtype is not None:
                weights = self.wire.roundtrip_state(weights)
            updates.append(make_client_update(client, weights, {}, n))
        averaged = self.aggregator.aggregate(updates)
        if self.wire.dtype is not None:
            averaged = {**self.client_side.state_dict(), **averaged}
        self.client_side.load_state_dict(averaged)
        return

    # override
    def _eval_logits(self, idx, split, epoch):
        self.model.eval()
        self.head.eval()
        out = []
        for batch in self._batches(idx, self.args.eval_batch_size, shuffle=False):
            clients = self.data.clients[batch.numpy()]
            logits = torch.empty(len(batch), self.data.num_classes, device=self.device)
            for client in np.unique(clients):
                rows = torch.from_numpy(np.flatnonzero(clients == client))
                sub = batch[rows]
                # Inference never re-scores channels: a batch index past any calibration window.
                self.compressor.begin_batch(epoch, 1 << 30, 1, client)
                with self._autocast():
                    z = self.model.front(CameraImager.normalize(self.inputs[sub.to(self.device)]))
                    z, payload = self.compressor.compress_eval(z)
                    logits[rows.to(self.device)] = self._logits(self.model.rear(z), sub).float()
                if split == "val":
                    self.byte_meter.add(client, "up", "val", int(payload.up_bytes.sum()) + payload.up_meta, epoch)
            out.append(logits)
        return torch.cat(out)
