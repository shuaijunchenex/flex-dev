"""CCT-20 native locations, sequence-safe training cohorts and held-out evaluation."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .dataset_loader_args import DatasetLoaderArgs
from .dataset_loader_factory import DatasetLoaderFactory
from .image_benchmark_data import ImageCatalog, ImageRecord, content_hash
from .loader._dataset_loader_cct20 import DatasetLoader_CCT20


class CCT20Locations:
    """Use the existing CCT-20 parser and preserve its sequence and category definitions."""

    @staticmethod
    def _sample_sequences(rows, limit, rng):
        groups = defaultdict(list)
        for row in rows:
            groups[row.cluster].append(row)
        sequences = sorted(groups)
        rng.shuffle(sequences)
        selected = []
        for key in sequences:
            if len(selected) + len(groups[key]) <= limit:
                selected.extend(groups[key])
        if not selected:
            raise ValueError(f"No complete sequence fits train_limit_per_location={limit} at {rows[0].domain}")
        return selected

    @classmethod
    def prepare(cls, config: dict) -> tuple[ImageCatalog, dict, np.ndarray]:
        if (config.get("split") != "native" or config.get("clients") != "per_domain"
                or config.get("clients_per_domain", 1) != 1):
            raise ValueError("CCT-20 requires split: native, clients: per_domain and one client per location")
        if any(config.get(k) is not None for k in ("classes", "domains", "limit", "val_fraction")):
            raise ValueError("CCT-20 uses native classes and splits. Use location_count and train_limit_per_location")
        count, limit = config.get("location_count", 10), config.get("train_limit_per_location", 256)
        if type(count) is not int or count < 1 or type(limit) is not int or limit < 1:
            raise ValueError("location_count and train_limit_per_location must be positive integers")
        root = Path(config["root"])
        files = DatasetLoader_CCT20._split_files(root, config.get("split_files"))
        # Client node preparation requests the same catalog repeatedly in one process.
        # Avoid rereading and checking every image path, but invalidate edited annotations.
        versions = tuple((name, path.resolve(), path.stat().st_mtime_ns, path.stat().st_size)
                         for name, path in sorted(files.items()))
        return cls._cohort(root, versions, config.get("images_root"), config.get("include_empty", True),
                           count, limit, int(config.get("split_seed", 0)))

    @classmethod
    @lru_cache(maxsize=1)
    def _cohort(cls, root, versions, images_root, include_empty, count, limit, seed):
        args = DatasetLoaderArgs(dict(
            name="cct20", root=str(root), split_files={name: path for name, path, *_ in versions},
            images_root=images_root, include_empty=include_empty,
            sequence_policy="sequence_safe", shuffle=False, num_workers=0, is_download=False))
        datasets = DatasetLoaderFactory.create(args).datasets
        classes = tuple(datasets["train"].classes)
        by_location = defaultdict(list)
        for row in datasets["train"].samples:
            by_location[row.domain].append(row)
        locations = sorted(by_location, key=lambda d: (-len(by_location[d]), d))[:count]
        if len(locations) < count:
            raise ValueError(f"Requested {count} CCT-20 training locations, found {len(locations)}")
        rng = np.random.default_rng(seed)
        rows = {"train": [row for d in locations for row in cls._sample_sequences(by_location[d], limit, rng)]}
        for name in ("cis_val", "cis_test", "trans_test"):
            if name not in datasets:
                raise ValueError(f"CCT-20 requires the native {name} split")
            samples = datasets[name].samples
            if name == "trans_test":
                if any(row.domain in by_location for row in samples):
                    raise ValueError("CCT-20 trans_test contains a training location")
                rows[name] = samples
            else:
                rows[name] = [row for row in samples if row.domain in locations]
            if not rows[name]:
                raise ValueError(f"No CCT-20 {name} samples for the selected locations")

        # One-shot protocols route all evaluation payloads through existing training
        # nodes. A held-out sequence gets a transport node only, never a training role.
        unseen = sorted({row.cluster for row in rows["trans_test"]})
        routes = {key: locations[i % count] for i, key in enumerate(unseen)}
        samples = {row.sample_id: (name, row) for name, group in rows.items() for row in group}
        records, owners = {}, []
        split = dict(ids=[], labels=[], domains=[], clusters=[], split=[], native_split=[], timestamps=[])
        for sid, (name, row) in sorted(samples.items()):
            records[sid] = ImageRecord(sid, row.label, name, row.domain, row.path)
            owners.append(f"client.{routes.get(row.cluster, row.domain)}")
            split["ids"].append(sid)
            split["labels"].append(row.label)
            split["domains"].append(row.domain)
            split["clusters"].append(row.cluster)
            split["split"].append({"train": "train", "cis_val": "val"}.get(name, "test"))
            split["native_split"].append(name)
            split["timestamps"].append(row.metadata.get("datetime"))
        digest = content_hash(dict(classes=classes, rows=split))
        return ImageCatalog("cct20", classes, records, digest), split, np.asarray(owners)


class LocationEvaluation:
    """Separate validation, seen-site test and unseen-site test in canonical evaluation order."""

    def __init__(self, images, split, classes):
        self.labels = images.labels[images.evaluation].numpy()
        self.locations = np.asarray(images.domains)[images.evaluation.numpy()]
        self.native = np.asarray(split["native_split"])[images.evaluation.numpy()]
        self.empty = np.asarray([classes[label].casefold() == "empty" for label in self.labels])
        self.groups = {name: np.flatnonzero(self.native == name) for name in ("cis_val", "cis_test", "trans_test")}

    def weights(self, target: str) -> torch.Tensor:
        """Give each native test population half the aggregate test mass, independent of train support."""
        if target not in ("source", "balanced_pooled"):
            raise ValueError(f"Unknown target: {target}")
        weights = torch.ones(len(self.labels))
        test_count = len(self.labels) - len(self.groups["cis_val"])
        for name, idx in self.groups.items():
            mass = len(idx) if name == "cis_val" else test_count / 2
            if target == "balanced_pooled":
                _, inverse, counts = np.unique(self.labels[idx], return_inverse=True, return_counts=True)
                weights[idx] = torch.as_tensor(mass / (len(counts) * counts[inverse]), dtype=torch.float32)
            else:
                weights[idx] = mass / len(idx)
        return weights

    def metadata(self, images, split, classes):
        train, evaluation = images.train.tolist(), images.evaluation.tolist()
        return dict(class_names=list(classes), train_clusters=[split["clusters"][i] for i in train],
                    train_locations=[images.domains[i] for i in train],
                    train_timestamps=[split["timestamps"][i] for i in train],
                    evaluation_timestamps=[split["timestamps"][i] for i in evaluation],
                    evaluation_clusters=[split["clusters"][i] for i in evaluation],
                    evaluation_clients=images.clients[evaluation].tolist(),
                    evaluation_locations=self.locations.tolist(), evaluation_labels=self.labels.tolist(),
                    evaluation_native_split=self.native.tolist(), evaluation_empty=self.empty.tolist())

    def metrics(self, correct: list[int]) -> dict:
        values = np.asarray(correct, dtype=float)
        result = {}
        for name, idx in self.groups.items():
            labels, locations, scores = self.labels[idx], self.locations[idx], values[idx]
            recall = [scores[labels == label].mean() for label in np.unique(labels)]
            result[name] = dict(samples=len(idx), accuracy=float(scores.mean()), macro_recall=float(np.mean(recall)),
                                empty_fraction=float(self.empty[idx].mean()),
                                location_accuracy={str(d): float(scores[locations == d].mean())
                                                   for d in np.unique(locations)})
        return result
