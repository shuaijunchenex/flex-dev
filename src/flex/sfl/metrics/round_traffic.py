"""Translate split protocol events into the shared communication ledger."""
from flex.ml_utils.communication import ByteMeter


class SplitRoundTraffic:
    """Generic split runs report initial and subsequent broadcasts when sent."""

    def __init__(self, meter: ByteMeter, initial_traffic):
        self.meter = meter
        for node, counts in initial_traffic.items():
            self.meter.add(node, "down", "sync", counts["adapter_down"], epoch=0)

    def _front_bytes(self, node, counts):
        return counts["adapter_up"], counts["adapter_down"]

    def finish_round(self, round_id, traffic):
        result = {}
        for node, counts in traffic.items():
            front_up, front_down = self._front_bytes(node, counts)
            totals = self.meter.record_round(
                node, round_id,
                up={"sync": front_up, "activation": counts["activation_up"], "label": counts["label_up"]},
                down={"sync": front_down, "grad": counts["cut_grad_down"]})
            result[node] = dict(**totals, front_up=front_up, front_down=front_down,
                                activation_up=counts["activation_up"], label_up=counts["label_up"],
                                cut_grad_down=counts["cut_grad_down"])
            if "index_up" in counts:
                result[node]["index_up"] = counts["index_up"]
        return result


class VisionRoundTraffic(SplitRoundTraffic):
    """Charge only broadcasts consumed by training, excluding the final evaluation copy."""

    def __init__(self, meter: ByteMeter, initial_traffic):
        self.meter = meter
        self._single = len(initial_traffic) == 1
        self._pending = {node: counts["adapter_down"] for node, counts in initial_traffic.items()}

    def _front_bytes(self, node, counts):
        if self._single:
            return 0, 0
        download = self._pending[node]
        self._pending[node] = counts["adapter_down"]
        return counts["adapter_up"], download
