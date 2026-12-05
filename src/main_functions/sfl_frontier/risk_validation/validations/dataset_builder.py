from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from flex.ml_data_loader.image_benchmark_data import content_hash
from flex.ml_data_process.sensor_corruption import SensorCorruption
from flex.ml_utils import console
from flex.sfl.codec import FeatureCodec
from flex.sfl.data import CameraCatalogLoader, CameraImager, CameraSplit
from flex.sfl.decomposition import TargetWeighting
from flex.sfl.models.split_mobilenetv2 import NNModel_SplitMobileNetV2
from flex.sfl.trainer import SflDataBundle
from flex.sfl.trainer.image_augmenter import ImageAugmenter


class DatasetBuilder:
    """
    " Data of one dataset section: split, camera images and frozen features per condition, bundles.

    Images (uint8) and features (fp16) are cached under ``cache_root`` keyed by the dataset, the
    split, the condition and the code versions, so studies share them and never rebuild them.
    Groups are the catalog's domains; clients are one client (``single``) or one per domain.
    """

    CACHE_VERSION = 1
    FEATURE_BATCH = 64
    VIEW_SEED = 1000

    def __init__(self, dataset: dict, cache_root: str | Path, device: str = "cpu", pretrained: bool = True):
        self.cfg = dict(dataset)
        self.device = torch.device(device)
        self.pretrained = pretrained
        self.catalog = CameraCatalogLoader.load(self.cfg["name"], self.cfg["root"], classes=self.cfg.get("classes"),
                                                domains=self.cfg.get("domains"))
        if self.cfg.get("split", "cell") == "official":
            self.split = CameraSplit.official_split(self.catalog, int(self.cfg.get("split_seed", 0)),
                                                    val_fraction=float(self.cfg.get("val_fraction", 0.2)))
            if self.cfg.get("limit"):
                self.split = self._limit(self.split, int(self.cfg["limit"]))
        else:
            self.split = CameraSplit.cell_split(self.catalog, int(self.cfg.get("split_seed", 0)),
                                                limit=self.cfg.get("limit"))
        self.domain_names = sorted(set(self.split["domains"]))
        self.groups = np.array([self.domain_names.index(d) for d in self.split["domains"]])
        if self.cfg.get("clients", "single") == "per_domain":
            self.clients = np.array([f"client.{d}" for d in self.split["domains"]])
        else:
            self.clients = np.array(["client.1"] * len(self.split["ids"]))
        key = content_hash(dict(name=self.catalog.name, source=self.catalog.source_sha256, ids=self.split["ids"],
                                split=self.split["split"], version=self.CACHE_VERSION,
                                corruption=SensorCorruption.VERSION, pretrained=pretrained))[:16]
        self.cache = Path(cache_root) / f"{self.catalog.name}_{key}"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.imager = CameraImager(size=int(self.cfg.get("size", 224)), resize=int(self.cfg.get("resize", 256)))
        self._codecs: dict = {}
        return

    @staticmethod
    def _limit(split: dict, limit: int) -> dict:
        keep, seen = [], {}
        for i, (s, y) in enumerate(zip(split["split"], split["labels"])):
            if seen.get((s, y), 0) < limit:
                seen[(s, y)] = seen.get((s, y), 0) + 1
                keep.append(i)
        return {k: [v[i] for i in keep] for k, v in split.items()}

    @property
    def num_classes(self) -> int:
        return len(self.catalog.classes)

    def describe(self) -> dict:
        counts = {s: self.split["split"].count(s) for s in ("train", "val", "test")}
        return dict(dataset=self.catalog.name, classes=self.num_classes, domains=self.domain_names, counts=counts,
                    cache=str(self.cache))

    def images(self, condition: str) -> torch.Tensor:
        target = self.cache / condition.replace(":", "-") / "images.pt"
        if not target.is_file():
            console.out(f"[data] {self.catalog.name} {condition}: camera images")
            target.parent.mkdir(parents=True, exist_ok=True)
            records = [self.catalog.records[s] for s in self.split["ids"]]
            torch.save(self.imager.capture_batch(records, condition), target)
        return torch.load(target, weights_only=True)

    def features(self, condition: str, entry: str) -> torch.Tensor:
        target = self.cache / condition.replace(":", "-") / f"{entry}.pt"
        if not target.is_file():
            console.out(f"[data] {self.catalog.name} {condition}: frozen features at {entry}")
            torch.save(self._extract(self.images(condition), entry), target)
        return torch.load(target, weights_only=True)

    def feature_views(self, condition: str, entry: str, views: int) -> torch.Tensor:
        """
        " ``[views, train samples, ...]``: frozen features of augmented copies of the training images

        View ``v`` always uses the same augmentation draws, so ``k`` views are the first ``k`` of any larger set.
        """
        train = torch.from_numpy(np.flatnonzero(np.array(self.split["split"]) == "train"))
        out = []
        for view in range(views):
            target = self.cache / condition.replace(":", "-") / f"{entry}-view{view}.pt"
            if not target.is_file():
                console.out(f"[data] {self.catalog.name} {condition}: augmented view {view} at {entry}")
                augmenter = ImageAugmenter(self.VIEW_SEED + view)
                images = self.images(condition)[train]
                augmented = torch.cat([augmenter(images[s:s + self.FEATURE_BATCH])
                                       for s in range(0, len(images), self.FEATURE_BATCH)])
                torch.save(self._extract(augmented, entry), target)
            out.append(torch.load(target, weights_only=True))
        return torch.stack(out)

    def _extract(self, images: torch.Tensor, entry: str) -> torch.Tensor:
        front = torch.nn.Sequential(*NNModel_SplitMobileNetV2.backbone_layers(self.pretrained)[
            : NNModel_SplitMobileNetV2.ENTRIES[entry] + 1]).to(self.device).eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(images), self.FEATURE_BATCH):
                x = CameraImager.normalize(images[s:s + self.FEATURE_BATCH].to(self.device))
                out.append(front(x).half().cpu())
        return torch.cat(out)

    def feature_codec(self, entry: str, bits: int, pool: bool) -> FeatureCodec:
        """
        " A codec calibrated once on the clean training features, as the server would before deployment
        """
        key = (entry, bits, pool)
        if key not in self._codecs:
            train = torch.from_numpy(np.flatnonzero(np.array(self.split["split"]) == "train"))
            clean = self.features("clean", entry)[train]
            if pool:
                clean = torch.nn.functional.avg_pool2d(clean.float(), 2)
            self._codecs[key] = FeatureCodec(bits, pool).calibrate(clean)
        return self._codecs[key]

    def bundle(self, condition: str, *, images: bool = False, features_entry: str | None = None,
               feature_views: int = 0, target: str = "source", weighting: str | None = None) -> SflDataBundle:
        """
        " A bundle for one run; ``weighting`` picks ``pooled`` or ``within_group`` training weights
        """
        labels = np.array(self.split["labels"])
        weights = TargetWeighting.compute(labels, self.groups, self.split["split"], self.num_classes,
                                          len(self.domain_names), target)
        return SflDataBundle(
            labels=torch.from_numpy(labels).long(), split=np.array(self.split["split"]), clients=self.clients,
            groups=torch.from_numpy(self.groups).long(), num_classes=self.num_classes,
            num_groups=len(self.domain_names), clusters=np.array(self.split["clusters"]),
            images=self.images(condition) if images else None,
            features=self.features(condition, features_entry) if features_entry else None,
            feature_views=self.feature_views(condition, features_entry, feature_views) if feature_views else None,
            train_weights=None if weighting is None else torch.from_numpy(weights[weighting]).float(),
            eval_weights=torch.from_numpy(weights["eval"]).float())

    def write_manifest(self, path: Path) -> None:
        path.write_text(json.dumps(dict(self.describe(), ids=self.split["ids"], split=self.split["split"])),
                        encoding="utf-8")
        return
