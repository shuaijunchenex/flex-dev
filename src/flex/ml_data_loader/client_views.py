"""Construct client loaders from an existing Office split manifest."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from flex.ml_data_loader.dataset_loader import DatasetLoader
from flex.ml_data_loader.image_benchmark_data import ImageBenchmarkDataset, image_transform
from flex.ml_data_loader.image_epoch import iter_image_epoch


@dataclass
class ClientViews:
    client_id: str
    domain: str
    train_loader: DataLoader
    monitor_loader: DataLoader
    final_loader: DataLoader
    seed: int

    @property
    def shard_size(self):
        return len(self.train_loader.dataset)

    @property
    def data_sample_num(self):
        return self.shard_size

    def train_batches(self, round_id, local_epoch):
        seed_parts = (self.seed, self.client_id, round_id, local_epoch)
        return iter_image_epoch(self.train_loader, seed_parts=seed_parts)


def _subsample_ids(ids, node_id, spec):
    """Keep a stable, seed-dependent fraction of one client's training ids in order."""
    ratio = float(spec["ratio"])
    if not 0 < ratio <= 1:
        raise ValueError("train_subsample ratio must be in (0, 1]")
    keep = max(1, int(round(ratio * len(ids))))
    if keep >= len(ids):
        return list(ids)
    digest = hashlib.sha256(f'{int(spec["seed"])}:{node_id}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    chosen = rng.choice(len(ids), size=keep, replace=False)
    return [ids[i] for i in sorted(chosen.tolist())]


def build_client_views(catalog, manifest, node_ids, seed, batch_size, *, sample_limit=None,
                       train_subsample=None):
    """Build views for the actual roster; sample_limit is for bounded smoke runs."""
    views = {}
    for node_id in node_ids:
        row = manifest["clients"][node_id]
        datasets = {}
        for split in ("train", "monitor", "final"):
            ids = row[split]
            if sample_limit is not None and len(ids) > sample_limit:
                # Spread smoke examples across the full ordered split.
                ids = [ids[i] for i in np.linspace(0, len(ids) - 1, sample_limit, dtype=int)]
            if split == "train" and train_subsample is not None:
                ids = _subsample_ids(ids, node_id, train_subsample)
            datasets[split] = ImageBenchmarkDataset(catalog, ids, image_transform(catalog.name, split == "train"))
        loaders = {split: DatasetLoader.create_loader(dataset, batch_size, shuffle=split == "train",
                                                             num_workers=0, generator=torch.Generator())
                   for split, dataset in datasets.items()}
        views[node_id] = ClientViews(node_id, row["domain"], loaders["train"],
                                     loaders["monitor"], loaders["final"], seed)
    return views
