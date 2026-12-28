"""Federated camera runs exchange only the synchronized model state."""
from __future__ import annotations

from ..schema import Traffic
from .result_reader import ResultReader


class FLReader(ResultReader):
    def identify(self) -> tuple[str, str]:
        model = self.server["nn_model"]
        strategy = self.client["strategy"]["strategy_name"]
        fixed = self.strategy.get("fixed_keys") or []
        if strategy != self.server["strategy"]["strategy_name"]:
            raise ValueError("FL client and server strategies disagree")
        if model["name"] == "mobilenet_v2" and strategy == "fedavg" and not fixed:
            return "fedavg", "full"
        if model["name"] == "mobilenet_v2_lora":
            variant = f"r{model['lora_rank_conv']}"
            if strategy == "fedavg" and not fixed:
                return "fedit", variant
            if strategy == "ffa_lora" and fixed == ["lora_A"]:
                return "ffa_lora", variant
        raise ValueError(f"Unsupported FL strategy, model or fixed keys: {strategy}, {model['name']}, {fixed}")

    def traffic(self, info: dict, records: list[dict]) -> list[Traffic]:
        events = []
        for row in records:
            for client, sent in row["traffic"].items():
                if set(sent) != {"up", "down"}:
                    raise ValueError("FL traffic must contain only up and down state bytes")
                events.append(Traffic(client, row["round"], sync_up=sent["up"], sync_down=sent["down"]))
        return events
