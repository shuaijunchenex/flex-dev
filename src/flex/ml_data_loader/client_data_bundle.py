from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


class ClientRows:
    """Index rows by client ID, preserving the order of the original samples."""

    clients: np.ndarray

    @property
    def client_ids(self) -> list[str]:
        return sorted(set(self.clients.tolist()))

    def _row_indices(self, mask: np.ndarray, client: str | None = None) -> torch.Tensor:
        if client is not None:
            mask = mask & (self.clients == client)
        return torch.from_numpy(np.flatnonzero(mask))


@dataclass
class ClientDataBundle(ClientRows):
    """Inputs and optional sample weights for a training run, one row per sample.

    ``groups`` are ground-truth groups, used only by analysis heads and weights. ``train_weights``
    reweight the training loss. ``eval_weights`` define the
    deployment-weighted metric on validation and test samples (uniform when ``None``).
    ``feature_views`` are frozen features of augmented copies of the training images.
    """
    labels: torch.Tensor
    split: np.ndarray
    clients: np.ndarray
    groups: torch.Tensor
    num_classes: int
    num_groups: int = 1
    clusters: np.ndarray | None = None
    images: torch.Tensor | None = None
    features: torch.Tensor | None = None
    feature_views: torch.Tensor | None = None      # [views, train samples, ...], rows in indices("train") order
    train_weights: torch.Tensor | None = None
    eval_weights: torch.Tensor | None = None

    def __post_init__(self):
        n = len(self.labels)
        self.split = np.asarray(self.split)
        self.clients = np.asarray(self.clients).astype(str)
        for name in ("split", "clients", "groups"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has {len(getattr(self, name))} rows, labels have {n}")
        if self.feature_views is not None and self.feature_views.shape[1] != int((self.split == "train").sum()):
            raise ValueError("feature_views must hold one row per training sample")
        if self.clusters is None:
            self.clusters = np.arange(n).astype(str)
        return

    def __len__(self):
        return len(self.labels)

    def indices(self, split: str, client: str | None = None) -> torch.Tensor:
        return self._row_indices(self.split == split, None if client is None else str(client))

    def train_counts(self) -> dict[str, int]:
        return {c: len(self.indices("train", c)) for c in self.client_ids}

    @staticmethod
    def batches(idx: torch.Tensor, batch_size: int, *, generator: torch.Generator | None = None) -> list[torch.Tensor]:
        """Preserve row order unless the caller supplies a shuffle generator."""
        if generator is not None:
            idx = idx[torch.randperm(len(idx), generator=generator)]
        return [idx[start:start + batch_size] for start in range(0, len(idx), batch_size)]

    def bytes_by_client(self, idx: torch.Tensor, sizes: np.ndarray) -> dict[str, int]:
        """Group aligned per-row payloads by their source client."""
        if sizes.shape != (len(idx),) or sizes.dtype.kind not in "iu" or (sizes < 0).any():
            raise ValueError("Expected one nonnegative integer byte count per input row")
        clients = self.clients[idx.numpy()]
        return {client: int(sizes[clients == client].sum()) for client in np.unique(clients)}
