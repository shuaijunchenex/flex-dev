"""Recover front sync, labels, disjoint activation values, coordinates and gradients."""
from __future__ import annotations

from ..schema import Traffic
from .result_reader import ResultReader


class SplitReader(ResultReader):
    _rear = {"shared": "v2", "weighted_gradient": "v1", "author_average": "author"}
    _methods = {"sfl_vision": "splitfed", "sfl_vision_lora": "splitlora", "sfl_vision_local": "local_loss"}

    def identify(self) -> tuple[str, str]:
        name = self.client["strategy"]["strategy_name"]
        method = self._methods[name]
        rear = self.strategy["rear_mode"]
        mode = self._rear[rear]
        if rear == "shared" and method != "splitfed":
            mode = "shared"
        model = self.client["nn_model"]
        cut = self.server["nn_model"]["split_cut"]
        if model["cut_entry"] != cut:
            raise ValueError("The front and server declare different cuts")
        compression = self.server.get("cut_compression", {})
        if self.client.get("cut_compression", {}) != compression:
            raise ValueError("Different client and server compression")
        expected = {"rear_mode": rear, "cut": cut, "client_strategy": name, "cut_compression": compression,
                    "needs_cut_grad": method != "local_loss", "local_epochs": self.client["training"]["epochs"]}
        for key, value in expected.items():
            if key in self.protocol and self.protocol[key] != value:
                raise ValueError(f"Split protocol conflicts with YAML: {key}")

        variant = f"{mode}_{cut.lower()}"
        if compression.get("method", "none") != "none":
            if method != "splitfed" or compression["method"] != "rand_topk_eq7":
                raise ValueError("Unsupported split compression or client strategy")
            method = "randtopk"
            variant += f"_{100 * compression['ratio']:g}pct"
            if compression.get("explore", 0.1) != 0.1:
                variant += f"_explore{compression['explore']:g}"
        elif method == "splitlora":
            variant += f"_r{model['front_lora_rank']}"
            if model["rear_lora_rank"] != model["front_lora_rank"]:
                variant += f"_rear{model['rear_lora_rank']}"
        elif method == "local_loss" and model.get("aux_hidden"):
            variant += f"_aux{model['aux_hidden']}"
        return method, variant

    def traffic(self, info: dict, records: list[dict]) -> list[Traffic]:
        sparse = self.server.get("cut_compression", {}).get("method") == "rand_topk_eq7"
        local = self.client["strategy"]["strategy_name"] == "sfl_vision_local"
        events = []
        for row in records:
            for client, sent in row["traffic"].items():
                # The JSONL activation total already includes per-sample index bytes.
                index = sent["index_up"] if sparse else 0
                if sent.get("index_up", 0) != index or index > sent["activation_up"]:
                    raise ValueError("Invalid index_up component in split traffic")
                event = Traffic(client, row["round"], sync_up=sent["front_up"], sync_down=sent["front_down"],
                                activation_up=sent["activation_up"] - index, index_up=index,
                                label_up=sent["label_up"], cut_grad_down=sent["cut_grad_down"])
                self.check_totals(event, sent)
                if local and event.cut_grad_down:
                    raise ValueError("Local loss cannot return cut gradients")
                events.append(event)
        return events
