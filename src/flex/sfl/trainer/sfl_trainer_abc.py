from __future__ import annotations

from abc import ABC, abstractmethod
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..byte_meter import ByteMeter
from ..compression.cut_compressor_abc import AbstractCutCompressor
from ..codec.feature_codec import FeatureCodec
from ..codec.image_codec import ImageCodec
from .group_conditional_head import GroupConditionalHead
from .sfl_data_bundle import SflDataBundle
from .sfl_train_record import SflTrainRecord
from .sfl_trainer_args import SflTrainerArgs
from .temperature_scaler import TemperatureScaler


class AbstractSflTrainer(ABC):
    """
    " SFL trainer base: a template ``train()`` with byte metering and per-epoch checkpoints.

    Runtime objects are injected with the setters (model, data, codecs, compressor); every
    configuration value comes from ``SflTrainerArgs``. ``train()`` calls ``_before_train``,
    then ``_train_epoch`` for every epoch and ``_checkpoint`` every ``eval_every`` epochs, then
    ``_after_train``; subclasses implement the three abstract hooks.
    """

    EMBED = 1280

    def __init__(self, args: SflTrainerArgs):
        self.args = args
        self.device = torch.device(args.device)
        self.model = None
        self.data: SflDataBundle | None = None
        self.compressor: AbstractCutCompressor | None = None
        self.feature_codec: FeatureCodec | None = None
        self.image_codec: ImageCodec | None = None
        self.byte_meter = ByteMeter()
        self.head = None
        self.record: SflTrainRecord | None = None
        self.generator: torch.Generator | None = None
        return

    # Setters return self so a trainer can be built in one chain.
    def set_model(self, model):
        self.model = model
        return self

    def set_data(self, data: SflDataBundle):
        self.data = data
        return self

    def set_compressor(self, compressor: AbstractCutCompressor | None):
        self.compressor = compressor
        return self

    def set_feature_codec(self, codec: FeatureCodec | None):
        self.feature_codec = codec
        return self

    def set_image_codec(self, codec: ImageCodec | None):
        self.image_codec = codec
        return self

    def set_byte_meter(self, meter: ByteMeter):
        self.byte_meter = meter
        return self

    def train(self) -> SflTrainRecord:
        if self.model is None or self.data is None:
            raise RuntimeError("set_model() and set_data() must be called before train()")
        start = time.time()
        torch.manual_seed(self.args.seed)
        self.generator = torch.Generator().manual_seed(self.args.seed)
        test, val = self.data.indices("test").numpy(), self.data.indices("val").numpy()
        self.record = SflTrainRecord(trainer_type=self.args.trainer_type, config=self.args.to_dict(),
                                     test_ids=test.tolist(), val_ids=val.tolist(),
                                     test_clusters=self.data.clusters[test].tolist())
        self.model.to(self.device)
        self._charge_labels()
        self._before_train()
        for epoch in range(1, self.args.epochs + 1):
            self._train_epoch(epoch)
            if epoch % self.args.eval_every == 0 or epoch == self.args.epochs:
                self._checkpoint(epoch)
        self._after_train()
        self.record.bytes = self.byte_meter.to_dict()
        self.record.seconds = time.time() - start
        return self.record

    ########################################
    # Abstract methods

    @abstractmethod
    def _before_train(self) -> None:
        """
        " Prepare inputs, charge one-shot uploads, build the head and the optimizers
        """
        pass

    @abstractmethod
    def _train_epoch(self, epoch: int) -> None:
        pass

    @abstractmethod
    def _eval_logits(self, idx: torch.Tensor, split: str, epoch: int) -> torch.Tensor:
        """
        " Logits of samples ``idx`` through the deployment path (no gradient)
        """
        pass

    def _after_train(self) -> None:
        return

    ########################################
    # Shared helpers

    def _build_head(self):
        hidden = self.args.head_hidden
        if self.args.head == "group_conditional":
            self.head = GroupConditionalHead(self.EMBED, self.data.num_classes, self.data.num_groups,
                                             hidden=hidden).to(self.device)
        elif hidden:
            self.model.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.EMBED, hidden), nn.ReLU(), nn.Dropout(0.2),
                                            nn.Linear(hidden, self.data.num_classes)).to(self.device)
            self.head = self.model.head
        else:
            self.head = self.model.head
        return self.head

    def _logits(self, embedding: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        if self.args.head == "group_conditional":
            return self.head(embedding, self.data.groups[idx].to(embedding.device))
        return self.head(embedding)

    def _optimizer(self, params) -> torch.optim.Optimizer:
        config = dict(self.args.optimizer)
        kind = config.pop("type", "adamw").lower()
        params = [p for p in params if p.requires_grad]
        if kind == "adamw":
            return torch.optim.AdamW(params, **config)
        if kind == "adam":
            return torch.optim.Adam(params, **config)
        if kind == "sgd":
            return torch.optim.SGD(params, **config)
        raise ValueError(f"Unknown optimizer type: {kind}")

    def _loss(self, logits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        y = self.data.labels[idx].to(logits.device)
        nll = F.cross_entropy(logits.float(), y, reduction="none")
        if self.args.sample_weighting == "target":
            w = self.data.train_weights[idx].to(logits.device).float()
            return (nll * w).sum() / w.sum()
        return nll.mean()

    def _batches(self, idx: torch.Tensor, batch_size: int, shuffle: bool) -> list[torch.Tensor]:
        if shuffle:
            idx = idx[torch.randperm(len(idx), generator=self.generator)]
        return [idx[s:s + batch_size] for s in range(0, len(idx), batch_size)]

    def _autocast(self):
        enabled = self.device.type == "cuda" and self.args.amp
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=enabled)

    def _charge_labels(self) -> None:
        for client in self.data.client_ids:
            n = len(self.data.indices("train", client)) + len(self.data.indices("val", client))
            self.byte_meter.add(client, "up", "label", n * self.args.label_bytes)
        return

    def _charge_per_sample(self, idx: torch.Tensor, nbytes: np.ndarray, kind: str, epoch: int = 0) -> None:
        clients = self.data.clients[idx.numpy()]
        for client in np.unique(clients):
            self.byte_meter.add(client, "up", kind, int(nbytes[clients == client].sum()), epoch)
        return

    def _checkpoint(self, epoch: int) -> None:
        values, outputs = {}, {}
        for split in ("val", "test"):
            idx = self.data.indices(split)
            with torch.no_grad():
                logits = self._eval_logits(idx, split, epoch).float().cpu()
            y = self.data.labels[idx]
            nll = F.cross_entropy(logits, y, reduction="none")
            correct = (logits.argmax(1) == y).float()
            w = torch.ones(len(idx)) if self.data.eval_weights is None else self.data.eval_weights[idx].float()
            outputs[split] = (logits, y, w)
            values[f"{split}_ce"] = float((nll * w).sum() / w.sum())
            values[f"{split}_acc"] = float((correct * w).sum() / w.sum())
            if split == "test" and self.args.record_per_sample:
                values["test_nll"] = nll.tolist()
                values["test_correct"] = correct.int().tolist()
        if self.args.calibrate:
            values.update(self._calibrate(epoch, outputs))
        summary = self.byte_meter.summary(upto_epoch=epoch)
        kinds = {}
        clients = max(1, len(self.data.client_ids))
        for row in self.byte_meter.to_dict():
            if row["epoch"] <= epoch:
                kinds[row["kind"]] = kinds.get(row["kind"], 0) + row["bytes"] / clients
        self.record.add_checkpoint(epoch, bytes=summary, bytes_by_kind=kinds, **values)
        return

    def _calibrate(self, epoch: int, outputs: dict) -> dict:
        """
        " Temperature fitted on validation; keeps the per-sample NLL of the best calibrated epoch
        """
        temperature = TemperatureScaler.fit(*outputs["val"])
        nll = {split: TemperatureScaler.nll(logits, y, temperature) for split, (logits, y, _) in outputs.items()}
        ce = {split: float((nll[split] * w).sum() / w.sum()) for split, (_, _, w) in outputs.items()}
        best = self.record.calibrated
        if not best or ce["val"] < best["val_ce_cal"]:
            self.record.calibrated = dict(epoch=epoch, temperature=temperature, val_ce_cal=ce["val"],
                                          test_ce_cal=ce["test"], val_nll=nll["val"].tolist(),
                                          test_nll=nll["test"].tolist())
        return dict(temperature=temperature, val_ce_cal=ce["val"], test_ce_cal=ce["test"])
        kinds = {}
        clients = max(1, len(self.data.client_ids))
        for row in self.byte_meter.to_dict():
            if row["epoch"] <= epoch:
                kinds[row["kind"]] = kinds.get(row["kind"], 0) + row["bytes"] / clients
        self.record.add_checkpoint(epoch, bytes=summary, bytes_by_kind=kinds, **values)
        return
