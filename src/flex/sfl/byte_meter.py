from __future__ import annotations

from collections import defaultdict

from .sfl_type import EByteDirection, EByteKind


class ByteMeter:
    """
    " Exact per-client byte accounting of an SFL run.

    Every transfer is recorded under ``(client, direction, kind, epoch)``; epoch 0 holds
    what is sent before training (one-shot uploads). Totals can be cut at any epoch, which
    is what a byte-budget frontier needs.
    """

    def __init__(self):
        self._bytes: dict[tuple[str, EByteDirection, EByteKind, int], int] = defaultdict(int)
        return

    def add(self, client_id: str, direction: str | EByteDirection, kind: str | EByteKind, nbytes: int, epoch: int = 0):
        if nbytes < 0:
            raise ValueError(f"nbytes must be nonnegative, got {nbytes}")
        self._bytes[(str(client_id), EByteDirection(direction), EByteKind(kind), int(epoch))] += int(nbytes)
        return self

    def total(self, client_id: str | None = None, direction: str | EByteDirection | None = None,
              kind: str | EByteKind | None = None, upto_epoch: int | None = None) -> int:
        """
        " Sum of the matching transfers; ``None`` matches everything
        """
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
        """
        " Mean and max per-client bytes, split by direction, up to an epoch
        """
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
