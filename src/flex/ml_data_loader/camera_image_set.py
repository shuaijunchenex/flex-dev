from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .client_data_bundle import ClientRows


class CameraImageSet(ClientRows):
    """Captured uint8 images, labels and train/evaluation indices shared across loaders.

    ``capture`` applies the configured catalog, split, client assignment and sensor
    condition once so every method can use the same images.
    """

    _captured: dict = {}                # per process: every loader of a run shares one captured set

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, train: torch.Tensor, evaluation: torch.Tensor,
                 *, ids: list | None = None, split: list | None = None, clients: np.ndarray | None = None,
                 domains: list | None = None, num_classes: int | None = None):
        if images.dtype != torch.uint8 or images.ndim != 4 or len(images) != len(labels):
            raise ValueError("Expected uint8 [N, 3, H, W] images with one label each")
        self.images, self.labels = images, labels.long()
        self.train, self.evaluation = train.long(), evaluation.long()
        self.ids, self.split, self.domains = ids, split, domains
        self.num_classes = int(self.labels.max()) + 1 if num_classes is None else int(num_classes)
        self.clients = np.array(["client.1"] * len(labels)) if clients is None else np.asarray(clients).astype(str)
        self.location_evaluation = None
        self.sample_metadata = {}
        return

    def client_rows(self, client: str) -> torch.Tensor:
        """Training rows of one client."""
        train = np.zeros(len(self.labels), dtype=bool)
        train[self.train.numpy()] = True
        return self._row_indices(train, client)

    def evaluation_weights(self, target: str = "source") -> torch.Tensor:
        """Validation and test weights in evaluation order, using domains as groups."""
        from flex.ml_data_process.target_weighting import TargetWeighting

        if self.location_evaluation is not None:
            return self.location_evaluation.weights(target)
        if self.split is None or self.domains is None:
            raise ValueError("Evaluation weights need the split and the domains of every sample")
        names = sorted(set(self.domains))
        groups = np.array([names.index(d) for d in self.domains])
        weights = TargetWeighting.compute(self.labels.numpy(), groups, self.split, self.num_classes, len(names),
                                          target)["eval"]
        return torch.from_numpy(weights[self.evaluation.numpy()]).float()

    def subset(self, rows: torch.Tensor) -> Dataset:
        return _CameraRows(self, rows.long())

    @classmethod
    def capture(cls, dataset: dict, condition: str, cache_dir: str | Path | None = None) -> CameraImageSet:
        """
        " Images of ``dataset`` under a sensor ``condition``.

        ``dataset`` names the catalog (``catalog``, ``root``, optional ``classes`` and ``domains``), the split
        (``split``: ``cell`` or ``official``, ``split_seed``, ``limit``, ``val_fraction``), the clients
        (``single`` or ``per_domain``, ``clients_per_domain``; ``CameraSplit.assign_clients``) and the capture
        size (``size``, ``resize``). Training rows are the
        ``train`` split; evaluation rows are validation then test rows, in sample-id order. With ``cache_dir``
        the captured images are stored once per content key. ``train_fraction: 0.5``
        subsamples training rows after assignment. CCT-20 uses ``split: native`` to
        hold out entire locations with independent evaluation weights.
        """
        from flex.ml_data_process.camera_imager import CameraImager
        from flex.ml_data_process.sensor_corruption import SensorCorruption
        from .camera_catalog import CameraCatalogLoader
        from .camera_split import CameraSplit
        from .image_benchmark_data import content_hash

        mode, per_domain = dataset.get("clients", "single"), int(dataset.get("clients_per_domain", 1))
        seed, fraction = int(dataset.get("split_seed", 0)), dataset.get("train_fraction", 1)
        if isinstance(fraction, bool) or fraction not in (0.5, 1):
            raise ValueError("camera_images train_fraction must be 1 or 0.5")
        native = dataset.get("split") == "native"
        clients = None
        if native:
            from .camera_locations import CCT20Locations, LocationEvaluation

            if dataset["catalog"] != "cct20":
                raise ValueError("The native location split requires catalog: cct20")
            if fraction != 1:
                raise ValueError("CCT-20 uses train_limit_per_location to preserve whole sequences")
            catalog, split, clients = CCT20Locations.prepare(dataset)
        else:
            catalog = CameraCatalogLoader.load(dataset["catalog"], dataset["root"], classes=dataset.get("classes"),
                                               domains=dataset.get("domains"))
            split = CameraSplit.from_config(catalog, dataset)
            if fraction == 0.5:
                clients = CameraSplit.assign_clients(split, mode, per_domain, seed)
                split, clients = CameraSplit.half_training(split, clients, seed)
        size, resize = int(dataset.get("size", 224)), int(dataset.get("resize", 256))
        key = content_hash(dict(name=catalog.name, source=catalog.source_sha256, ids=split["ids"],
                                split=split["split"], condition=condition, size=size, resize=resize,
                                corruption=SensorCorruption.VERSION))[:16]
        memory_key = (key, mode, per_domain, seed, fraction)
        if memory_key in cls._captured:
            return cls._captured[memory_key]
        if clients is None:
            clients = CameraSplit.assign_clients(split, mode, per_domain, seed)
        target = None if cache_dir is None else Path(cache_dir) / f"{catalog.name}_{key}.pt"
        if target is not None and target.is_file():
            images = torch.load(target, weights_only=True)
        else:
            records = [catalog.records[s] for s in split["ids"]]
            images = CameraImager(size=size, resize=resize).capture_batch(records, condition)
            if target is not None:
                cls._save(images, target)
        kinds = np.array(split["split"])
        evaluation = np.concatenate([np.flatnonzero(kinds == "val"), np.flatnonzero(kinds == "test")])
        captured = cls(images, torch.tensor(split["labels"]), torch.from_numpy(np.flatnonzero(kinds == "train")),
                       torch.from_numpy(evaluation), ids=list(split["ids"]), split=list(split["split"]),
                       clients=clients, domains=list(split["domains"]), num_classes=len(catalog.classes))
        if native or fraction == 0.5:
            train = captured.train.tolist()
            captured.sample_metadata.update(train_ids=[captured.ids[i] for i in train],
                                            train_labels=captured.labels[train].tolist(),
                                            train_clients=clients[train].tolist())
        if native:
            captured.location_evaluation = LocationEvaluation(captured, split, catalog.classes)
            captured.sample_metadata.update(captured.location_evaluation.metadata(captured, split, catalog.classes))
        cls._captured[memory_key] = captured
        return captured

    @staticmethod
    def _save(images: torch.Tensor, target: Path) -> None:
        """
        " Write the cache atomically: runs in parallel processes may build and read the same entry
        """
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{os.getpid()}.partial")
        torch.save(images, partial)
        try:
            os.replace(partial, target)
        except OSError:                 # another process holds the finished file open (Windows)
            partial.unlink(missing_ok=True)
            if not target.is_file():
                raise

    def __deepcopy__(self, memo):
        return self

    def __repr__(self) -> str:
        return (f"CameraImageSet({len(self.images)} images {tuple(self.images.shape[1:])}, "
                f"{len(self.train)} train, {len(self.evaluation)} evaluation)")


class _CameraRows(Dataset):
    def __init__(self, images: CameraImageSet, rows: torch.Tensor):
        self.images, self.rows = images, rows
        return

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        return self.images.images[row], self.images.labels[row]
