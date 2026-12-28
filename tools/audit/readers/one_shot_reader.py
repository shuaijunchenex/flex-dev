"""Restore P7 training charges to epoch zero and retain separate evaluation uploads."""
from __future__ import annotations

from ..schema import Traffic
from .result_reader import ResultReader, count


class OneShotReader(ResultReader):
    def identify(self) -> tuple[str, str]:
        op = self.server["upload"]
        name = self.client["strategy"]["strategy_name"]
        if op != self.client["upload"]:
            raise ValueError("Client and server upload settings disagree")
        if name == "sfl_frozen_feature" and op["type"] == "frozen_feature":
            variant = f"{op['cut_entry'].lower()}_{op['feature_dtype']}_{op['views']}view"
            if not op["include_original"]:
                variant += "_augmented"
            if op["extraction_dtype"] != op["feature_dtype"]:
                variant += f"_extract{op['extraction_dtype']}"
            return "f", variant
        if name == "sfl_raw_image" and op["type"] == "raw_image" and op["allow_image_upload"] is True:
            return "r", f"{op['codec']}_{op['resolution']}_q{op['quality']}"
        raise ValueError("Unsupported upload protocol")

    def _validate_splits(self, info: dict) -> None:
        if not self.protocol:
            raise ValueError("Missing protocol.json for one-shot uploads")
        expected = {"training_mode": "one_shot", "progress_unit": "server_epoch", "upload_rounds": 1,
                    "server_epochs": info["rounds"], "upload": self.server["upload"]}
        if (any(self.protocol.get(k) != v for k, v in expected.items())
                or self.protocol.get("label_dtype", "int64") != "int64"
                or self.protocol.get("calibration_down_bytes", 0) != 0):
            raise ValueError("One-shot protocol conflicts with the experiment")
        clients = info["train_counts"]
        for split in ("train", "val", "test"):
            group = self.protocol["by_split"][split]
            if set(group) != set(clients):
                raise ValueError(f"Upload client mapping differs for {split}")
            for client, row in group.items():
                n = count(row["samples"], "samples")
                encoded = count(row["encoded_bytes"], "encoded_bytes")
                payload = count(row["payload_bytes"], "payload_bytes")
                logical = count(row["logical_upload_bytes"], "logical_upload_bytes")
                executed = count(row["executed_upload_bytes"], "executed_upload_bytes")
                cached = count(row["cached_samples"], "cached_samples")
                if split == "train" and n != clients[client]:
                    raise ValueError(f"Training sample count differs for {client}")
                if (count(row["label_bytes"], "label_bytes") != n * 8 or logical != encoded + n * 8
                        or payload > encoded or bool(encoded) != bool(n)):
                    raise ValueError(f"Invalid upload accounting for {split}/{client}")
                if (cached > n or executed > logical or (cached == 0 and executed != logical)
                        or (cached == n and executed) or (0 < cached < n and not 0 < executed < logical)
                        or (cached and self.protocol.get("cache_enabled") is False)):
                    raise ValueError(f"Inconsistent cache counts for {split}/{client}")
            if split != "train" and sum(r["samples"] for r in group.values()) != info["evaluation_split"].count(split):
                raise ValueError(f"Upload sample count differs for {split}")

    def _validate_ledger(self, info: dict) -> None:
        if "training_ledger" not in self.protocol:
            return  # Earlier P7 files have per-client by_split details only.
        ledger = {}
        for message in self.protocol["training_ledger"]:
            key = (info["clients"][message["client"]], message["kind"])
            if key in ledger or message["direction"] != "up" or count(message["epoch"], "epoch") != 0:
                raise ValueError("Duplicate or misrouted one-shot ledger event")
            ledger[key] = count(message["bytes"], "bytes")
        expected = {(client, kind): row[key]
                    for client, row in self.protocol["by_split"]["train"].items()
                    for kind, key in (("sample", "encoded_bytes"), ("label", "label_bytes"))}
        if ledger != expected:
            raise ValueError("One-shot training ledger conflicts with by_split")

    def traffic(self, info: dict, records: list[dict]) -> list[Traffic]:
        self._validate_splits(info)
        self._validate_ledger(info)
        for row in records[1:]:
            if any(value for sent in row["traffic"].values() for value in sent.values()):
                raise ValueError(f"Repeated one-shot upload at epoch {row['round']}")
        frozen = self.server["upload"]["type"] == "frozen_feature"
        groups = self.protocol["by_split"]
        events = []
        for client, sent in records[0]["traffic"].items():
            train = groups["train"][client]
            event = Traffic(client, 0, label_up=train["label_bytes"], executed_up=train["executed_upload_bytes"],
                            legacy_payload_bytes=train["payload_bytes"],
                            cached_samples=train["cached_samples"], feature_up=train["encoded_bytes"] if frozen else 0,
                            image_up=0 if frozen else train["encoded_bytes"],
                            val_up=groups["val"][client]["logical_upload_bytes"],
                            test_up=groups["test"][client]["logical_upload_bytes"])
            self.check_totals(event, sent)
            if (sent["label_up"] != event.label_up or sent["feature_up"] != event.feature_up
                    or sent["image_up"] != event.image_up or any(
                        value for name, value in sent.items()
                        if name not in ("label_up", "feature_up", "image_up", "up", "down"))):
                raise ValueError(f"JSONL and one-shot protocol disagree for {client}")
            events.append(event)
        return events
