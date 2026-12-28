"""Independent byte predictions for the FP16 MobileNetV2 camera experiments.

All K clients participate. One round consumes E passes over the N training rows.
One-shot messages are charged once, before any server epochs. No models are
constructed, downloaded or executed while building these predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from ..schema import Run


class _Front(NamedTuple):
    channels: int
    stride: int                 # 0 means global pooling
    floats: int                 # includes floating BN buffers
    counters: int               # int64 BN counters
    factor_a: int               # inputs summed over adapted pointwise convolutions
    factor_b: int               # outputs summed over those same convolutions

    @property
    def dense_bytes(self) -> int:
        return self.floats * 2 + self.counters * 8

    def adapter_bytes(self, rank: int, fixed_a: bool = False) -> int:
        return 2 * rank * (self.factor_b + (0 if fixed_a else self.factor_a))

    def elements(self, size: int) -> int:
        return self.channels * (ceil(size / self.stride) ** 2 if self.stride else 1)


# NNModel_SplitMobileNetV2.ENTRIES, width multiplier 1. The model-factory test
# re-counts each prefix and the adapter dimensions independently of this table.
_FRONTS = {
    "E1": _Front(24, 4, 17008, 9, 312, 304),
    "E2": _Front(32, 8, 59008, 18, 928, 928),
    "E3": _Front(96, 16, 558656, 39, 4288, 4352),
    "E4": _Front(160, 32, 1364864, 48, 7200, 7328),
    "E5": _Front(1280, 0, 2257984, 52, 8640, 9888),
}
_BACKBONE = _FRONTS["E5"]
_FL = ("fedavg", "fedit", "ffa_lora")
_SPLIT = ("splitfed", "randtopk", "splitlora", "local_loss")


@dataclass(frozen=True)
class Prediction:
    """Bytes sent by all clients in one round (or one upload)."""

    n_train: int
    sync_each_way: int
    values_up: int = 0         # cut or frozen features, excluding indices
    index_up: int = 0
    label_up: int = 0
    grad_down: int = 0

    @property
    def up_bytes(self) -> int:
        return self.sync_each_way + self.values_up + self.index_up + self.label_up

    @property
    def down_bytes(self) -> int:
        return self.sync_each_way + self.grad_down

    @property
    def total_bytes(self) -> int:
        return self.up_bytes + self.down_bytes

    @property
    def per_sample_bytes(self) -> float:
        return self.total_bytes / self.n_train


def _fl_sync(method: str, classes: int, rank: int) -> int:
    classifier = 2 * (_BACKBONE.channels + 1) * classes
    if method == "fedavg":
        return classifier + _BACKBONE.dense_bytes
    return classifier + _BACKBONE.adapter_bytes(rank, fixed_a=method == "ffa_lora")


def _split_sync(method: str, front: _Front, classes: int, rank: int, hidden: int) -> int:
    if method == "splitlora":
        return front.adapter_bytes(rank)
    if method == "local_loss":
        head = ((front.channels + 1) * hidden + (hidden + 1) * classes
                if hidden else (front.channels + 1) * classes)
        return front.dense_bytes + 2 * head
    return front.dense_bytes


def _estimate(method, n, clients, classes, size, rank, *, cut=None, ratio=None, epochs=1, views=1, hidden=0):
    if method in _FL:
        return Prediction(n, clients * _fl_sync(method, classes, rank))
    front = _FRONTS[cut]
    d = front.elements(size)
    if method == "f":
        return Prediction(n, 0, values_up=2 * d * views * n, label_up=8 * n)
    # Single-client split keeps its front local. The simulator does not charge
    # the server's evaluation-only copy in this case.
    sync = clients * _split_sync(method, front, classes, rank, hidden) if clients > 1 else 0
    kept = ceil(d * ratio) if method == "randtopk" else d
    # Eq. 7 uses a fixed-width index list rounded up independently per example.
    # The reverse message reuses these positions.
    indices = (kept * (d - 1).bit_length() + 7) // 8 if kept < d else 0
    examples = n * epochs
    values = examples * kept * 2
    return Prediction(n, sync, values, examples * indices, examples * 8, 0 if method == "local_loss" else values)


def _positive(*numbers) -> bool:
    return all(type(n) is int and n > 0 for n in numbers)


def _ratio(value) -> bool:
    return type(value) in (int, float) and isfinite(value) and 0 < value <= 1


def predict(run: Run) -> Prediction | None:
    """Use the effective YAML only. Never estimate a codec from its measured bytes."""
    method, n, k = run.method, run.n_train, run.clients
    if method not in (*_FL, *_SPLIT, "f") or not _positive(n, k) or k > n:
        return None
    strategy = run.roles.get("runner", {}).get("strategy", {})
    client, server = run.roles.get("client_yaml", {}), run.roles.get("server_yaml", {})
    selector = server.get("client_selection", {})
    if (strategy.get("wire_dtype") != "fp16" or strategy.get("bytes_per_value", "actual") != "actual"
            or selector.get("method") != "all" or selector.get("number") != k):
        return None
    model = client.get("nn_model", {})
    classes = model.get("num_classes")
    size = client.get("data_loader", {}).get("size")
    if not _positive(classes, size):
        return None
    if method in _FL:
        expected = "mobilenet_v2" if method == "fedavg" else "mobilenet_v2_lora"
        fixed = ["lora_A"] if method == "ffa_lora" else []
        if model.get("name") != expected or (strategy.get("fixed_keys") or []) != fixed:
            return None
        base_rank, multiplier = model.get("lora_rank_conv", 8), model.get("rank_ratio", 1.0)
        if not _positive(base_rank) or type(multiplier) not in (int, float) or not isfinite(multiplier):
            return None
        rank = round(base_rank * multiplier)
        return _estimate(method, n, k, classes, size, rank) if rank > 0 else None

    cut = model.get("cut_entry")
    if model.get("name") != "sfl_mobilenetv2" or not isinstance(cut, str) or cut not in _FRONTS:
        return None
    if method == "f":
        upload = client.get("upload", {})
        if (upload.get("type") != "frozen_feature" or upload.get("feature_dtype") != "fp16"
                or upload.get("compression") != "none" or upload.get("pooling") is not False
                or not _positive(upload.get("views")) or upload.get("cut_entry") != cut):
            return None
        return _estimate(method, n, k, classes, size, 0, cut=cut, views=upload["views"])

    compression = client.get("cut_compression", {})
    epochs = client.get("training", {}).get("epochs")
    rank, hidden = model.get("front_lora_rank", 0), model.get("aux_hidden", 0)
    if (strategy.get("front_sync") != "fedavg" or compression.get("value_dtype") != "fp16"
            or not _positive(epochs) or type(hidden) is not int or hidden < 0):
        return None
    if method == "splitlora" and not _positive(rank):
        return None
    ratio = compression.get("ratio")
    if method == "randtopk":
        if (compression.get("method") != "rand_topk_eq7" or not _ratio(ratio)
                or compression.get("value_bits") != 16 or compression.get("entropy_coding")):
            return None
    elif compression.get("method") != "none":
        return None
    return _estimate(method, n, k, classes, size, rank, cut=cut, ratio=ratio, epochs=epochs, hidden=hidden)


def _crossovers(settings: dict, prediction: Prediction):
    """Solve 2*K*(S_ref - S_front) = N*E*(A + G + L) for continuous K > 1."""
    method, front = settings["method"], _FRONTS[settings["cut"]]
    k, n = settings["clients"], settings["n_train"]
    classes, rank = settings["num_classes"], settings["rank"]
    split_sync = _split_sync(method, front, classes, rank, 0)
    cut_bytes = prediction.total_bytes - 2 * prediction.sync_each_way
    for reference in ("fedit", "ffa_lora"):
        ref_sync = _fl_sync(reference, classes, rank)
        difference = 2 * (ref_sync - split_sync)
        critical = cut_bytes / difference if difference > 0 else None
        yield dict(**settings, reference=reference,
                   status="modeled" if critical is not None else "no_positive_crossover",
                   critical_clients=critical,
                   critical_samples_per_client=n / critical if critical is not None else None,
                   max_round_ratio=2 * k * ref_sync / prediction.total_bytes)


def grid(config: dict) -> tuple[list[dict], list[dict]]:
    """Build the planning tables independently of observed training curves.

    Critical client counts describe the continuous multi-client model. The
    ratio uses the requested K, including its special local-front rule at K=1.
    """
    n, clients = config.get("n_train", 2080), config.get("clients", [4, 16, 64, 128])
    classes, size = config.get("num_classes", 65), config.get("image_size", 224)
    rank, epochs = config.get("rank", 8), config.get("local_epochs", 1)
    cuts, ratios = config.get("cuts", ["E2"]), config.get("ratios", [0.1, 0.01])
    views = config.get("views", 1)
    if not _positive(n, classes, size, rank, epochs, views):
        raise ValueError("theory requires positive integer n_train, num_classes, image_size, rank, local_epochs and views")
    for key, values in (("clients", clients), ("cuts", cuts), ("ratios", ratios)):
        if not isinstance(values, list) or not values or any(x in values[:i] for i, x in enumerate(values)):
            raise ValueError(f"theory.{key} requires a nonempty list of distinct entries")
    if not _positive(*clients) or max(clients) > n:
        raise ValueError("theory.clients must contain integer counts in [1, n_train]")
    if not all(isinstance(c, str) and c in _FRONTS for c in cuts):
        raise ValueError("theory.cuts supports MobileNetV2 E1 through E5")
    if not all(_ratio(r) for r in ratios):
        raise ValueError("theory.ratios must lie in (0, 1]")

    variants = [(method, None, None) for method in _FL]
    for cut in cuts:
        for method in (*_SPLIT, "f"):
            for ratio in ratios if method == "randtopk" else [None]:
                variants.append((method, cut, ratio))
    variants.append(("r", None, None))

    rows, crossovers = [], []
    for k in clients:
        for method, cut, ratio in variants:
            once = method in ("f", "r")
            settings = dict(method=method, cut=cut, ratio=ratio, clients=k, n_train=n, num_classes=classes,
                            image_size=size, rank=rank, local_epochs=None if once else epochs,
                            views=views if method == "f" else None, unit="upload" if once else "round")
            prediction = None if method == "r" else _estimate(
                method, n, k, classes, size, rank, cut=cut, ratio=ratio, epochs=epochs, views=views)
            rows.append(dict(**settings, status="modeled" if prediction else "encoded_size_required",
                             sync_each_way_bytes=prediction.sync_each_way if prediction else 0,
                             values_up=prediction.values_up if prediction else None,
                             index_up=prediction.index_up if prediction else 0,
                             label_up=prediction.label_up if prediction else 8 * n,
                             grad_down=prediction.grad_down if prediction else 0,
                             up_bytes=prediction.up_bytes if prediction else None,
                             down_bytes=prediction.down_bytes if prediction else 0,
                             total_bytes=prediction.total_bytes if prediction else None,
                             kib_per_sample=prediction.per_sample_bytes / 1024 if prediction else None))
            if method in _SPLIT:
                crossovers.extend(_crossovers(settings, prediction))
    return rows, crossovers
