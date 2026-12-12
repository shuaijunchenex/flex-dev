from __future__ import annotations

from abc import ABC, abstractmethod
import time

import numpy as np
import torch

from flex.ml_algorithms.optimizer_builder import OptimizerBuilder
from flex.ml_data_loader.client_data_bundle import ClientDataBundle
from flex.ml_models.split.classification_head import ClassificationHeadFactory
from flex.ml_utils.analysis.training_record import TrainingRecord
from flex.ml_utils.communication import ByteMeter, TensorWire
from flex.ml_utils.communication.codec.feature_codec import FeatureCodec
from flex.ml_utils.communication.codec.image_codec import ImageCodec
from flex.ml_utils.training_utils import TrainingUtils
from flex.model_trainer.indexed_classification import IndexedClassification
from ..compression.cut_compressor_abc import AbstractCutCompressor
from .sfl_trainer_args import SflTrainerArgs


class AbstractSflTrainer(ABC):
    """
    " SFL trainer base: a template ``train()`` with byte metering and per-epoch checkpoints.

    Runtime objects are injected with the setters (model, data, codecs, compressor); every
    configuration value comes from ``SflTrainerArgs``. ``train()`` calls ``_before_train``,
    then ``_train_epoch`` for every epoch and ``_checkpoint`` every ``eval_every`` epochs, then
    ``_after_train``; subclasses implement the three abstract hooks.
    """

    def __init__(self, args: SflTrainerArgs):
        self.args = args
        self.device = torch.device(args.device)
        self.amp_dtype = TrainingUtils.resolve_amp_dtype(self.device, args.amp_dtype) if args.amp else None
        self.scaler = None
        self.wire = TensorWire(args.wire_dtype)
        self.model = None
        self.data: ClientDataBundle | None = None
        self.compressor: AbstractCutCompressor | None = None
        self.feature_codec: FeatureCodec | None = None
        self.image_codec: ImageCodec | None = None
        self.byte_meter = ByteMeter()
        self.classification: IndexedClassification | None = None
        self.head = None
        self.record: TrainingRecord | None = None
        self.generator: torch.Generator | None = None
        return

    # Setters return self so a trainer can be built in one chain.
    def set_model(self, model):
        self.model = model
        return self

    def set_data(self, data: ClientDataBundle):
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

    def train(self) -> TrainingRecord:
        if self.model is None or self.data is None:
            raise RuntimeError("set_model() and set_data() must be called before train()")
        start = time.time()
        torch.manual_seed(self.args.seed)
        self.generator = torch.Generator().manual_seed(self.args.seed)
        test, val = self.data.indices("test").numpy(), self.data.indices("val").numpy()
        self.record = TrainingRecord(trainer_type=self.args.trainer_type, config=self.args.to_dict(),
                                     test_ids=test.tolist(), val_ids=val.tolist(),
                                     test_clusters=self.data.clusters[test].tolist())
        self.scaler = TrainingUtils.make_scaler(self.device, self.amp_dtype is not None, self.amp_dtype)
        if self.args.amp_dtype is not None or self.wire.dtype is not None:
            training_dtype = {torch.float16: "fp16", torch.bfloat16: "bf16", None: "fp32"}[self.amp_dtype]
            self.record.extra["precision"] = dict(amp_dtype=self.args.amp_dtype, wire_dtype=self.args.wire_dtype,
                                                   training_dtype=training_dtype)
        self.classification = IndexedClassification(self.data, sample_weighting=self.args.sample_weighting,
                                                    record_per_sample=self.args.record_per_sample,
                                                    calibrate=self.args.calibrate)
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
        self.head = ClassificationHeadFactory.create(
            self.model, kind=self.args.head, hidden=self.args.head_hidden, num_classes=self.data.num_classes,
            num_groups=self.data.num_groups, device=self.device)
        return self.head

    def _logits(self, embedding: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        if self.args.head == "group_conditional":
            return self.head(embedding, self.data.groups[idx].to(embedding.device))
        return self.head(embedding)

    def _optimizer(self, params) -> torch.optim.Optimizer:
        config = {"type": "adamw", **self.args.optimizer}
        return OptimizerBuilder(params, config, native_options=True).build()

    def _loss(self, logits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return self.classification.loss(logits, idx)

    def _batches(self, idx: torch.Tensor, batch_size: int, shuffle: bool) -> list[torch.Tensor]:
        """Keep the batch-order hook for comparisons that replay an FL loader."""
        return self.data.batches(idx, batch_size, generator=self.generator if shuffle else None)

    def _autocast(self):
        return TrainingUtils.make_autocast(self.device, self.amp_dtype is not None, self.amp_dtype)

    def _step(self, loss: torch.Tensor, *optimizers: torch.optim.Optimizer) -> None:
        """Use a single loss scale across the cut and update it once per backward pass."""
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        if self.scaler is None:
            loss.backward()
            for optimizer in optimizers:
                optimizer.step()
            return
        self.scaler.scale(loss).backward()
        for optimizer in optimizers:
            self.scaler.step(optimizer)
        self.scaler.update()

    def _charge_labels(self) -> None:
        for client in self.data.client_ids:
            n = len(self.data.indices("train", client)) + len(self.data.indices("val", client))
            self.byte_meter.add(client, "up", "label", n * self.args.label_bytes)
        return

    def _charge_per_sample(self, idx: torch.Tensor, nbytes: np.ndarray, kind: str, epoch: int = 0) -> None:
        for client, size in self.data.bytes_by_client(idx, nbytes).items():
            self.byte_meter.add(client, "up", kind, size, epoch)

    def _checkpoint(self, epoch: int) -> None:
        values = self.classification.evaluate(epoch, self._eval_logits, self.record, calibration=self._calibrate)
        summary = self.byte_meter.summary(upto_epoch=epoch)
        kinds = self.byte_meter.mean_by_kind(len(self.data.client_ids), upto_epoch=epoch)
        self.record.add_checkpoint(epoch, bytes=summary, bytes_by_kind=kinds, **values)
        return

    def _calibrate(self, epoch: int, outputs: dict) -> dict:
        return self.classification.calibration_metrics(epoch, outputs, self.record)
