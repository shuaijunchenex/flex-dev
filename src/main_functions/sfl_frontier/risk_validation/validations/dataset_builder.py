from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from flex.ml_data_loader.image_benchmark_data import content_hash
from flex.ml_data_process.sensor_corruption import SensorCorruption
from flex.ml_utils import console
from flex.ml_utils.communication.codec import FeatureCodec
from flex.ml_data_loader.camera_catalog import CameraCatalogLoader
from flex.ml_data_loader.camera_split import CameraSplit
from flex.ml_data_process.camera_imager import CameraImager
from flex.ml_data_process.target_weighting import TargetWeighting
from flex.ml_models.split.split_mobilenetv2 import NNModel_SplitMobileNetV2
from flex.ml_data_loader.client_data_bundle import ClientDataBundle
from flex.ml_data_process.image_augmenter import ImageAugmenter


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
        self.split = CameraSplit.from_config(self.catalog, self.cfg)
        self.domain_names = sorted(set(self.split["domains"]))
        self.groups = np.array([self.domain_names.index(d) for d in self.split["domains"]])
        self.clients = CameraSplit.assign_clients(self.split, self.cfg.get("clients", "single"),
                                                  int(self.cfg.get("clients_per_domain", 1)),
                                                  int(self.cfg.get("split_seed", 0)))
        key = content_hash(dict(name=self.catalog.name, source=self.catalog.source_sha256, ids=self.split["ids"],
                                split=self.split["split"], version=self.CACHE_VERSION,
                                corruption=SensorCorruption.VERSION, pretrained=pretrained))[:16]
        self.cache = Path(cache_root) / f"{self.catalog.name}_{key}"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.imager = CameraImager(size=int(self.cfg.get("size", 224)), resize=int(self.cfg.get("resize", 256)))
        self._codecs: dict = {}
        return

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

    def feature_views(self, condition: str, entry: str, views: int, with_original: bool = False) -> torch.Tensor:
        """
        " ``[views, train samples, ...]``: frozen features of ``views`` uploaded copies of every training image

        With ``with_original`` the first copy is the image itself and the others are augmented, so the server also
        trains on the features it sees at test time; otherwise every copy is augmented. Augmented copy ``v`` always
        uses the same draws, so ``k`` views are the first ``k`` of any larger set.
        """
        train = torch.from_numpy(np.flatnonzero(np.array(self.split["split"]) == "train"))
        out = [self.features(condition, entry)[train]] if with_original else []
        for view in range(1 if with_original else 0, views):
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
               feature_views: int = 0, views_with_original: bool = False, target: str = "source",
               weighting: str | None = None) -> ClientDataBundle:
        """
        " A bundle for one run; ``weighting`` picks ``pooled`` or ``within_group`` training weights
        """
        labels = np.array(self.split["labels"])
        weights = TargetWeighting.compute(labels, self.groups, self.split["split"], self.num_classes,
                                          len(self.domain_names), target)
        views = self.feature_views(condition, features_entry, feature_views, views_with_original) if feature_views else None
        return ClientDataBundle(
            labels=torch.from_numpy(labels).long(), split=np.array(self.split["split"]), clients=self.clients,
            groups=torch.from_numpy(self.groups).long(), num_classes=self.num_classes,
            num_groups=len(self.domain_names), clusters=np.array(self.split["clusters"]),
            images=self.images(condition) if images else None,
            features=self.features(condition, features_entry) if features_entry else None,
            feature_views=views,
            train_weights=None if weighting is None else torch.from_numpy(weights[weighting]).float(),
            eval_weights=torch.from_numpy(weights["eval"]).float())

    def write_manifest(self, path: Path) -> None:
        path.write_text(json.dumps(dict(self.describe(), ids=self.split["ids"], split=self.split["split"])),
                        encoding="utf-8")
        return
