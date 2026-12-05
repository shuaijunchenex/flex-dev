from __future__ import annotations

from collections import defaultdict

import numpy as np

from flex.ml_data_loader.image_benchmark_data import ImageCatalog


class CameraSplit:
    """
    " Fixed train / val / test splits of an image catalog.

    The result is a dict of parallel lists sorted by sample id: ``ids``, ``split``, ``labels``,
    ``domains`` and ``clusters``. A cluster is the underlying image: every sensor condition of
    one image shares its cluster, so statistics can resample images rather than versions.
    """

    @staticmethod
    def cell_split(catalog: ImageCatalog, seed: int, *, fractions=(0.6, 0.2, 0.2), limit: int | None = None) -> dict:
        """
        " Split every ``(domain, class)`` cell; ``limit`` keeps a few samples per cell (smoke).
        " Identical to ``test/sfl/rate_entry/data.make_split`` for the same seed.
        """
        cells = defaultdict(list)
        for sid, record in catalog.records.items():
            cells[(record.domain, record.label)].append(sid)
        rng = np.random.default_rng(seed)
        split = {}
        for key in sorted(cells, key=lambda k: (str(k[0]), k[1])):
            ids = sorted(cells[key])
            ids = [ids[i] for i in rng.permutation(len(ids))]
            if limit:
                ids = ids[:limit]
            n = len(ids)
            n_test = max(1, round(fractions[2] * n)) if n >= 3 else 0
            n_val = max(1, round(fractions[1] * n)) if n >= 3 else 0
            for i, sid in enumerate(ids):
                split[sid] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        return CameraSplit._result(catalog, split)

    @staticmethod
    def official_split(catalog: ImageCatalog, seed: int, *, val_fraction: float = 0.2,
                       train_names=("train",), test_names=("val", "test")) -> dict:
        """
        " Keep the official test split; carve validation out of the official train split per class
        """
        by_class = defaultdict(list)
        split = {}
        for sid, record in catalog.records.items():
            if record.split in train_names:
                by_class[record.label].append(sid)
            elif record.split in test_names:
                split[sid] = "test"
            else:
                raise ValueError(f"Record {sid} has split {record.split!r}, not in {train_names + test_names}")
        rng = np.random.default_rng(seed)
        for label in sorted(by_class):
            ids = sorted(by_class[label])
            ids = [ids[i] for i in rng.permutation(len(ids))]
            n_val = round(val_fraction * len(ids))
            for i, sid in enumerate(ids):
                split[sid] = "val" if i < n_val else "train"
        return CameraSplit._result(catalog, split)

    @staticmethod
    def _result(catalog: ImageCatalog, split: dict) -> dict:
        ids = sorted(split)
        return dict(ids=ids, split=[split[s] for s in ids],
                    labels=[catalog.records[s].label for s in ids],
                    domains=[catalog.records[s].domain or "all" for s in ids],
                    clusters=list(ids))
