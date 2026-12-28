"""Weighted classification on indexed examples, independent of how logits are produced."""
from __future__ import annotations

from collections.abc import Callable

import torch

from ..ml_algorithms.loss_function_builder import LossFunctionBuilder
from ..ml_data_loader.client_data_bundle import ClientDataBundle
from ..ml_utils.analysis.training_record import TrainingRecord
from .temperature_scaler import TemperatureScaler


class IndexedClassification:
    """Compute losses and validation/test metrics for a shared sample index."""

    def __init__(self, data: ClientDataBundle, *, sample_weighting: str, record_per_sample: bool, calibrate: bool):
        if sample_weighting not in ("none", "target"):
            raise ValueError(f"Unknown sample weighting: {sample_weighting}")
        if sample_weighting == "target" and data.train_weights is None:
            raise ValueError("Target weighting requires training weights")
        self.data = data
        self.sample_weighting = sample_weighting
        self.record_per_sample = record_per_sample
        self.calibrate = calibrate
        self.criterion = LossFunctionBuilder.build({"type": "CrossEntropyLoss", "reduction": "none"})

    def loss(self, logits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        y = self.data.labels[idx].to(logits.device)
        nll = self.criterion(logits.float(), y)
        if self.sample_weighting == "target":
            w = self.data.train_weights[idx].to(logits.device).float()
            return (nll * w).sum() / w.sum()
        return nll.mean()

    def evaluate(self, epoch: int, logits_for: Callable[[torch.Tensor, str, int], torch.Tensor],
                 record: TrainingRecord, *, calibration: Callable[[int, dict], dict] | None = None) -> dict:
        """Call the deployment path once per split and return scalar and optional per-sample metrics."""
        values, outputs = {}, {}
        for split in ("val", "test"):
            idx = self.data.indices(split)
            with torch.no_grad():
                logits = logits_for(idx, split, epoch).float().cpu()
            y = self.data.labels[idx]
            nll = self.criterion(logits, y)
            correct = (logits.argmax(1) == y).float()
            w = torch.ones(len(idx)) if self.data.eval_weights is None else self.data.eval_weights[idx].float()
            outputs[split] = (logits, y, w)
            values[f"{split}_ce"] = float((nll * w).sum() / w.sum())
            values[f"{split}_acc"] = float((correct * w).sum() / w.sum())
            if split == "test" and self.record_per_sample:
                values["test_nll"] = nll.tolist()
                values["test_correct"] = correct.int().tolist()
        if self.calibrate:
            values.update(self.calibration_metrics(epoch, outputs, record) if calibration is None
                          else calibration(epoch, outputs))
        return values

    @staticmethod
    def calibration_metrics(epoch: int, outputs: dict, record: TrainingRecord) -> dict:
        """
        Fit on validation data and retain test scores from the best validation epoch.
        """
        temperature = TemperatureScaler.fit(*outputs["val"])
        nll = {split: TemperatureScaler.nll(logits, y, temperature) for split, (logits, y, _) in outputs.items()}
        ce = {split: float((nll[split] * w).sum() / w.sum()) for split, (_, _, w) in outputs.items()}
        best = record.calibrated
        if not best or ce["val"] < best["val_ce_cal"]:
            record.calibrated = dict(epoch=epoch, temperature=temperature, val_ce_cal=ce["val"],
                                     test_ce_cal=ce["test"], val_nll=nll["val"].tolist(),
                                     test_nll=nll["test"].tolist())
        return dict(temperature=temperature, val_ce_cal=ce["val"], test_ce_cal=ce["test"])
