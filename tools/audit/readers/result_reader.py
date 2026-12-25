"""Shared checks for the three camera protocols."""
from __future__ import annotations

from abc import ABC, abstractmethod
import math

from ..schema import Traffic


def count(value, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected nonnegative integer {field}, got {value!r}")
    return value


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class ResultReader(ABC):
    """Map a verified experiment to an operating point and disjoint byte counts."""

    def __init__(self, roles: dict, protocol: dict):
        self.runner = roles["runner"]
        self.client = roles["client_yaml"]
        self.server = roles["server_yaml"]
        self.strategy = self.runner["strategy"]
        self.protocol = protocol

    @abstractmethod
    def identify(self) -> tuple[str, str]:
        """Return method and protocol variant, independent of the run's filename."""

    @abstractmethod
    def traffic(self, info: dict, records: list[dict]) -> list[Traffic]:
        """Decode client messages for this protocol."""

    def validate(self, info: dict, records: list[dict]) -> None:
        # Earlier runs stay unknown if precision was never logged.
        if "precision" in info:
            self._precision(info["precision"])
        self._clients(info)
        ids, splits, weights = (info[key] for key in ("evaluation_ids", "evaluation_split", "evaluation_weights"))
        if not all(isinstance(v, list) for v in (ids, splits, weights)):
            raise ValueError("Expected lists of evaluation IDs, splits and weights")
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Evaluation IDs must be unique nonempty strings")
        if set(splits) != {"val", "test"}:
            raise ValueError("Expected both val and test evaluation samples")
        if not all(_finite(w) for w in weights) or any(
                not any(w for w, s in zip(weights, splits) if s == name) for name in ("val", "test")):
            raise ValueError("Invalid evaluation weights or zero total weight for a split")
        for row in records:
            epoch = count(row["round"], "round")
            if set(row["traffic"]) != set(info["train_counts"]):
                raise ValueError(f"Round {epoch}: missing or unexpected clients in traffic")
            if not all(_finite(x) for x in row["nll"]) or not all(
                    type(x) is int and x in (0, 1) for x in row["correct"]):
                raise ValueError(f"Round {epoch}: invalid nll or correct values")
            metrics = row.get("metrics", {})
            if metrics.get("invalid_label_samples", 0) or metrics.get("total_test_samples", len(ids)) != len(ids):
                raise ValueError(f"Round {epoch}: evaluator reported invalid labels or sample count")
            for fields in row["traffic"].values():
                for name, value in fields.items():
                    count(value, name)

    def _clients(self, info: dict) -> None:
        clients, counts = info["clients"], info["train_counts"]
        n = sum(count(group["number"], "client count") for group in self.runner["client_nodes"].values())
        if not n or len(clients) != n or len(counts) != n or set(clients.values()) != set(counts):
            raise ValueError("Client mapping or train_counts does not match the configured nodes")
        if any(not client or not count(size, "train_counts") for client, size in counts.items()):
            raise ValueError("Missing client name or empty training partition")
        selection = self.server["client_selection"]
        if selection["method"] != "all" or selection["number"] != n:
            raise ValueError("Expected full client participation for camera baselines")
        if any(role["general"]["seed"] != info["seed"] for role in (self.client, self.server)):
            raise ValueError("Roles disagree on seed")

    def _precision(self, precision: dict) -> None:
        trainer = self.strategy if "amp_dtype" in self.strategy else self.client["trainer"]
        wire, amp, training = (precision[key] for key in ("wire_dtype", "amp_dtype", "training_dtype"))
        if wire != self.strategy.get("wire_dtype") or amp != trainer.get("amp_dtype"):
            raise ValueError("Precision differs from the YAML request")
        if training != "fp32" and (not trainer.get("use_amp") or training != amp):
            raise ValueError("Invalid training precision or AMP fallback")
        for name in ("wire_dtype", "training_dtype", "amp_dtype"):
            if name in self.protocol and self.protocol[name] != precision[name]:
                raise ValueError(f"Protocol and JSONL disagree on {name}")

    @staticmethod
    def check_totals(event: Traffic, fields: dict) -> None:
        if event.up != fields["up"] or event.down != fields["down"]:
            raise ValueError(f"Traffic components disagree with totals for {event.client}, epoch {event.epoch}")
