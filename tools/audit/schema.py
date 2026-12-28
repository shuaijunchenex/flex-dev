"""The common audit representation. No training nodes or model imports."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json

import numpy as np


@dataclass(slots=True)
class Traffic:
    """Disjoint payload components, in bytes. A missing measurement stays unknown."""

    client: str
    epoch: int
    sync_up: int = 0
    sync_down: int = 0
    activation_up: int = 0
    index_up: int = 0
    label_up: int = 0
    cut_grad_down: int = 0
    feature_up: int = 0
    image_up: int = 0
    executed_up: int | None = None
    cached_samples: int = 0
    legacy_payload_bytes: int | None = None
    val_up: int | None = None
    test_up: int | None = None

    @property
    def up(self) -> int:
        return self.sync_up + self.activation_up + self.index_up + self.label_up + self.feature_up + self.image_up

    @property
    def down(self) -> int:
        return self.sync_down + self.cut_grad_down

    @property
    def total(self) -> int:
        return self.up + self.down


@dataclass(slots=True)
class Point:
    epoch: int
    kib_per_sample: float
    val_accuracy: float
    test_accuracy: float
    val_nll: float
    test_nll: float
    correct: np.ndarray
    nll: np.ndarray
    worst_domain_accuracy: float | None = None


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(slots=True)
class Run:
    folder: Path
    experiment: Path
    fingerprint: str
    roles: dict
    info: dict
    method: str
    variant: str
    records: list[dict]
    traffic: list[Traffic]
    protocol: dict = field(default_factory=dict)
    points: list[Point] = field(default_factory=list)
    test_ids: tuple[str, ...] = ()
    test_weights: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def run_id(self) -> str:
        return digest([self.fingerprint, self.folder.as_posix()])[:16]

    @property
    def family(self) -> str:
        if self.method in ("f", "r"):
            return self.method.upper()
        return "FL" if self.method in ("fedavg", "fedit", "ffa_lora") else "SFL"

    @property
    def seed(self) -> int:
        return self.info["seed"]

    @property
    def clients(self) -> int:
        return len(self.info["train_counts"])

    @property
    def n_train(self) -> int:
        return sum(self.info["train_counts"].values())

    @property
    def dataset(self) -> str:
        return self.info["data_loader"]["catalog"]

    @property
    def condition(self) -> str:
        return self.info["data_loader"]["condition"]

    @property
    def training_dtype(self) -> str:
        return self.info.get("precision", {}).get("training_dtype", "unknown")

    @property
    def wire_dtype(self) -> str:
        return self.info.get("precision", {}).get("wire_dtype", "unknown")

    @property
    def lr(self):
        role = "server_yaml" if self.family in ("F", "R") else "client_yaml"
        return self.roles[role].get("optimizer", {}).get("lr")

    @property
    def op(self) -> str:
        parts = [self.method, self.variant, self.wire_dtype]
        if self.lr is not None:
            parts.append(f"lr{self.lr}")
        return "/".join(str(v) for v in parts if v)

    @property
    def progress_unit(self) -> str:
        return "server_epoch" if self.family in ("F", "R") else "communication_round"

    @property
    def cut(self) -> str | None:
        if self.family in ("F", "SFL"):
            return self.roles["client_yaml"]["nn_model"]["cut_entry"]
        return None

    @property
    def ratio(self) -> float | None:
        return self.roles["client_yaml"].get("cut_compression", {}).get("ratio")
