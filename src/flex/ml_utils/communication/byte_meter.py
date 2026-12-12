from __future__ import annotations

from collections import defaultdict
from numbers import Integral

from .byte_types import EByteDirection, EByteKind


class ByteMeter:
    """Per-client byte accounting for federated rounds and one-shot uploads.

    Every transfer is recorded under ``(client, direction, kind, epoch)``; epoch 0 holds
    what is sent before training (one-shot uploads). Totals can be cut at any epoch, which
    is what a byte-budget frontier needs.
    """

    def __init__(self):
        self._bytes: dict[tuple[str, EByteDirection, EByteKind, int], int] = defaultdict(int)
        return

    @staticmethod
    def _size(value) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"Expected a nonnegative integer byte count, got {value!r}")
        return int(value)

    def add(self, client_id: str, direction: str | EByteDirection, kind: str | EByteKind, nbytes: int, epoch: int = 0):
        size = self._size(nbytes)
        self._bytes[(str(client_id), EByteDirection(direction), EByteKind(kind), int(epoch))] += size
        return self

    def record_round(self, client_id: str, epoch: int, *, up: dict, down: dict) -> dict[str, int]:
        """Record one client's transfers and return the directional totals for listeners.

        Use round 0 for initialization. Strategies decide when each transfer is
        charged. Repeated calls accumulate, just like add().
        """
        # Validate the entire record before changing the ledger.
        transfers = [(direction, EByteKind(kind), self._size(size))
                     for direction, components in (("up", up), ("down", down))
                     for kind, size in components.items()]
        totals = {"up": 0, "down": 0}
        for direction, kind, size in transfers:
            self.add(client_id, direction, kind, size, epoch)
            totals[direction] += size
        return totals

    def mean_by_kind(self, client_count: int, upto_epoch: int | None = None) -> dict[str, float]:
        """Average over the supplied roster, including clients with no transfers."""
        if client_count <= 0:
            raise ValueError("client_count must be positive")
        totals = defaultdict(int)
        for (_, _, kind, epoch), nbytes in self._bytes.items():
            if upto_epoch is None or epoch <= upto_epoch:
                totals[str(kind)] += nbytes
        return {kind: total / client_count for kind, total in totals.items()}

    def total(self, client_id: str | None = None, direction: str | EByteDirection | None = None,
              kind: str | EByteKind | None = None, upto_epoch: int | None = None) -> int:
        """Sum the matching transfers. A None filter matches everything."""
        direction = None if direction is None else EByteDirection(direction)
        kind = None if kind is None else EByteKind(kind)
        return sum(n for (c, d, k, e), n in self._bytes.items()
                   if (client_id is None or c == str(client_id)) and (direction is None or d == direction)
                   and (kind is None or k == kind) and (upto_epoch is None or e <= upto_epoch))

    @property
    def clients(self) -> list[str]:
        return sorted({c for c, _, _, _ in self._bytes})

    def per_client(self, direction: str | EByteDirection | None = None, upto_epoch: int | None = None) -> dict[str, int]:
        return {c: self.total(c, direction, upto_epoch=upto_epoch) for c in self.clients}

    def summary(self, upto_epoch: int | None = None) -> dict:
        """Mean and maximum bytes over clients present in the ledger."""
        out = {}
        for direction in (None, EByteDirection.up, EByteDirection.down):
            values = list(self.per_client(direction, upto_epoch).values()) or [0]
            key = "total" if direction is None else str(direction)
            out[key] = dict(mean=sum(values) / len(values), max=max(values))
        return out

    def to_dict(self) -> list[dict]:
        return [dict(client=c, direction=str(d), kind=str(k), epoch=e, bytes=n)
                for (c, d, k, e), n in sorted(self._bytes.items())]

    @staticmethod
    def from_dict(rows: list[dict]) -> ByteMeter:
        meter = ByteMeter()
        for row in rows:
            meter.add(row["client"], row["direction"], row["kind"], row["bytes"], row["epoch"])
        return meter
