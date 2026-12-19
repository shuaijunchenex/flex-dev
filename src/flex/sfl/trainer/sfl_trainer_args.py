from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flex.ml_utils.key_value_args import KeyValueArgs


@dataclass
class SflTrainerArgs(KeyValueArgs):
    """
    " SFL trainer arguments, read from the ``sfl_trainer`` yaml section
    """
    trainer_type: str = "frozen_cached"
    device: str = "cpu"
    seed: int = 1
    epochs: int = 30
    batch_size: int = 64
    eval_batch_size: int = 256
    optimizer: dict | None = None
    augment: bool = False
    eval_every: int = 1
    head: str = "plain"                  # plain | group_conditional
    sample_weighting: str = "none"       # none | target
    record_per_sample: bool = True
    client_order: str = "seeded"         # seeded | fixed (split_round)
    label_bytes: int = 1
    sync_bytes_per_value: int = 2        # historical width estimate when wire_dtype is absent
    amp: bool = True
    amp_dtype: str | None = None         # auto by default, explicit fp16 scales CUDA gradients
    wire_dtype: str | None = None        # opt in to actual FP16 floating-point transmissions
    calibrate: bool = False              # temperature-scale every checkpoint on validation (estimators)
    head_hidden: int = 0                 # > 0: a hidden layer of this width in the head (capacity check)
    aux_hidden: int = 0                  # split_local: > 0 a hidden layer of this width in the auxiliary head

    def __init__(self, config_dict: dict[str, Any] | None = None, is_clone_dict=False):
        super().__init__(config_dict, is_clone_dict)
        if config_dict is not None and "sfl_trainer" in config_dict:
            self.set_args(config_dict["sfl_trainer"], is_clone_dict)

        self.trainer_type = self.get("trainer_type", "frozen_cached")
        self.device = self.get("device", "cpu")
        self.seed = int(self.get("seed", 1))
        self.epochs = int(self.get("epochs", 30))
        self.batch_size = int(self.get("batch_size", 64))
        self.eval_batch_size = int(self.get("eval_batch_size", 256))
        self.optimizer = dict(self.get("optimizer", None) or {"type": "adamw", "lr": 3e-4, "weight_decay": 1e-4})
        self.augment = bool(self.get("augment", False))
        self.eval_every = int(self.get("eval_every", 1))
        self.head = self.get("head", "plain")
        self.sample_weighting = self.get("sample_weighting", "none")
        self.record_per_sample = bool(self.get("record_per_sample", True))
        self.client_order = self.get("client_order", "seeded")
        self.label_bytes = int(self.get("label_bytes", 1))
        self.sync_bytes_per_value = int(self.get("sync_bytes_per_value", 2))
        self.amp = bool(self.get("amp", True))
        self.amp_dtype = self.get("amp_dtype")
        self.wire_dtype = self.get("wire_dtype")
        if self.amp_dtype == "fp16" and not self.amp:
            raise ValueError("amp_dtype: fp16 requires amp: true")
        if self.wire_dtype == "fp16" and self.sync_bytes_per_value != 2:
            raise ValueError("wire_dtype: fp16 requires sync_bytes_per_value: 2")
        self.calibrate = bool(self.get("calibrate", False))
        self.head_hidden = int(self.get("head_hidden", 0))
        self.aux_hidden = int(self.get("aux_hidden", 0))
        if self.head not in ("plain", "group_conditional"):
            raise ValueError(f"Unknown head: {self.head}")
        if self.sample_weighting not in ("none", "target"):
            raise ValueError(f"Unknown sample_weighting: {self.sample_weighting}")
        return

    def to_dict(self) -> dict:
        return dict(trainer_type=self.trainer_type, device=self.device, seed=self.seed, epochs=self.epochs,
                    batch_size=self.batch_size, eval_batch_size=self.eval_batch_size, optimizer=self.optimizer,
                    augment=self.augment, eval_every=self.eval_every, head=self.head,
                    sample_weighting=self.sample_weighting, record_per_sample=self.record_per_sample,
                    client_order=self.client_order, label_bytes=self.label_bytes,
                    sync_bytes_per_value=self.sync_bytes_per_value, amp=self.amp, calibrate=self.calibrate,
                    head_hidden=self.head_hidden, aux_hidden=self.aux_hidden,
                    **{key: value for key, value in (("amp_dtype", self.amp_dtype), ("wire_dtype", self.wire_dtype))
                       if value is not None})
