from __future__ import annotations

from pathlib import Path

import numpy as np
from torchvision.datasets.folder import IMG_EXTENSIONS

from ..dataset_loader_args import DatasetLoaderArgs
from ._local_image_splits import LocalImageSample, LocalImageSplitLoader


_DOMAINS = {"art": "Art", "clipart": "Clipart", "product": "Product", "realworld": "Real World"}


class DatasetLoader_OfficeHome(LocalImageSplitLoader):
    dataset_name = "office_home"

    @staticmethod
    def _domain_key(name: str) -> str:
        return "".join(char for char in name.lower() if char.isalnum())

    @classmethod
    def _domain_dirs(cls, root: Path) -> dict[str, Path]:
        domains = {}
        for path in sorted(root.iterdir()):
            key = cls._domain_key(path.name)
            if path.is_dir() and key in _DOMAINS:
                name = _DOMAINS[key]
                if name in domains:
                    raise ValueError(f"Repeated Office-Home domain {name!r} under {root}")
                domains[name] = path
        return domains

    def _create_inner(self, args: DatasetLoaderArgs) -> None:
        root = Path(args.root)
        if not root.is_dir():
            raise FileNotFoundError(f"Office-Home data not found at {root}")
        domains = self._domain_dirs(root)
        wrapped = root / "OfficeHomeDataset_10072016"
        if not domains and wrapped.is_dir():
            domains = self._domain_dirs(wrapped)
        requested = args.get("domains")
        if requested is not None:
            if isinstance(requested, str):
                requested = [requested]
            keys = {self._domain_key(name) for name in requested}
            if not keys or not keys <= _DOMAINS.keys():
                raise ValueError(f"Invalid Office-Home domains: {requested}")
            names = {_DOMAINS[key] for key in keys}
            if missing := names - domains.keys():
                raise FileNotFoundError(f"Office-Home domains missing under {root}: {sorted(missing)}")
            domains = {name: path for name, path in domains.items() if name in names}
        if not domains:
            raise FileNotFoundError(f"Expected Office-Home domain directories under {root}")

        train_fraction = float(args.get("train_fraction", 0.6))
        val_fraction = float(args.get("val_fraction", 0.2))
        test_fraction = 1 - train_fraction - val_fraction
        if not all(0 < fraction < 1 for fraction in (train_fraction, val_fraction, test_fraction)):
            raise ValueError("Office-Home split fractions must each be positive and sum to one")
        cells = {}
        for domain, directory in sorted(domains.items()):
            for folder in sorted(path for path in directory.iterdir() if path.is_dir() and not path.name.startswith(".")):
                paths = sorted(path for path in folder.rglob("*")
                               if path.is_file() and path.suffix.lower() in IMG_EXTENSIONS and not path.name.startswith("."))
                if paths:
                    cells[domain, folder.name] = paths
        classes = sorted({label for _, label in cells})
        labels = {name: index for index, name in enumerate(classes)}
        rng = np.random.default_rng(int(args.get("split_seed", 0)))
        samples = {name: [] for name in ("train", "val", "test")}
        for (domain, label), images in cells.items():
            n = len(images)
            n_val = min(n - 2, max(1, round(val_fraction * n))) if n >= 3 else 0
            n_test = min(n - n_val - 1, max(1, round(test_fraction * n))) if n >= 3 else 0
            for position, index in enumerate(rng.permutation(n)):
                image = images[index]
                split = "test" if position < n_test else "val" if position < n_test + n_val else "train"
                sample_id = f"{domain}/{image.relative_to(domains[domain]).as_posix()}"
                samples[split].append(LocalImageSample(sample_id, image, labels[label], domain, domain, domain))
        self.set_splits(args, samples, classes)
