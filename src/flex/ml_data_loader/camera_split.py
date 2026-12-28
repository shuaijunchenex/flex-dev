from __future__ import annotations

from collections import defaultdict

import numpy as np

from flex.ml_data_loader.image_benchmark_data import ImageCatalog


class CameraSplit:
    """Fixed train / val / test splits of an image catalog.

    The result contains parallel lists sorted by sample ID. Every sensor condition
    of a given image shares the same cluster for resampling.
    """

    @classmethod
    def from_config(cls, catalog: ImageCatalog, config: dict) -> dict:
        """Apply the same split and optional sample limit in all camera experiments."""
        seed = int(config.get("split_seed", 0))
        limit = config.get("limit")
        if config.get("split", "cell") != "official":
            return cls.cell_split(catalog, seed, limit=limit)

        split = cls.official_split(catalog, seed, val_fraction=float(config.get("val_fraction", 0.2)))
        if not limit:
            return split

        # An official split is capped per split and class after assignment.
        # A cell split samples per domain and class before assignment.
        limit = int(limit)
        keep, seen = [], defaultdict(int)
        for i, key in enumerate(zip(split["split"], split["labels"])):
            if seen[key] < limit:
                seen[key] += 1
                keep.append(i)
        return {k: [v[i] for i in keep] for k, v in split.items()}

    @staticmethod
    def cell_split(catalog: ImageCatalog, seed: int, *, fractions=(0.6, 0.2, 0.2), limit: int | None = None) -> dict:
        """Split each domain/class cell after optional seeded subsampling."""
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
    def assign_clients(split: dict, mode: str = "single", per_domain: int = 1, seed: int = 0) -> np.ndarray:
        """
        " The client of every sample: ``single`` (``client.1``) or ``per_domain`` (``client.<domain>``).

        With ``per_domain`` > 1 every domain is dealt to that many clients ``client.<domain>.<j>``: the samples
        of each ``(domain, class, split)`` cell, shuffled with ``seed``, go round-robin, continuing from cell to
        cell, so the clients of a domain get its classes in proportion and sizes within one sample.
        """
        if mode == "single":
            return np.array(["client.1"] * len(split["ids"]))
        if mode != "per_domain":
            raise ValueError(f"Unknown client mode {mode}; expected single or per_domain")
        if per_domain == 1:
            return np.array([f"client.{d}" for d in split["domains"]])
        width = len(str(per_domain))
        cells = defaultdict(list)
        for i, key in enumerate(zip(split["domains"], split["labels"], split["split"])):
            cells[key].append(i)
        rng = np.random.default_rng(seed)
        turn, out = defaultdict(int), [""] * len(split["ids"])
        for domain, label, kind in sorted(cells, key=lambda k: (str(k[0]), k[1], k[2])):
            rows = cells[(domain, label, kind)]
            for i in rng.permutation(len(rows)):
                out[rows[i]] = f"client.{domain}.{turn[(domain, kind)] % per_domain + 1:0{width}d}"
                turn[(domain, kind)] += 1
        clients = np.array(out)
        train = np.array(split["split"]) == "train"
        expected = {f"client.{d}.{j:0{width}d}" for d in set(split["domains"]) for j in range(1, per_domain + 1)}
        empty = sorted(expected - set(clients[train]))
        if empty:
            raise ValueError(f"Clients without training samples: {empty[:3]} (fewer than {per_domain} per domain)")
        return clients

    @staticmethod
    def half_training(split: dict, clients: np.ndarray, seed: int) -> tuple[dict, np.ndarray]:
        """Halve every domain/class cell while keeping each client's floor or ceiling half.

        Pair rows within each cell and separately within each client. Alternating
        along the resulting paths and even cycles selects one row per pair.
        Unpaired rows are allowed only on the client side, so class and domain
        proportions (and hence evaluation weights) stay exactly unchanged.
        """
        cells, owners = defaultdict(list), defaultdict(list)
        for i, kind in enumerate(split["split"]):
            if kind == "train":
                cells[split["domains"][i], split["labels"][i]].append(i)
                owners[clients[i]].append(i)
        if any(len(rows) % 2 for rows in cells.values()):
            raise ValueError("train_fraction: 0.5 requires even training counts in every domain/class")
        if any(len(rows) < 2 for rows in owners.values()):
            raise ValueError("train_fraction: 0.5 requires at least two training samples per client")

        rng = np.random.default_rng(seed)
        partners = defaultdict(list)
        for groups in (cells, owners):
            for rows in groups.values():
                rng.shuffle(rows)
                for a, b in zip(rows[::2], rows[1::2]):
                    partners[a].append(b)
                    partners[b].append(a)
        chosen = {}
        for start in partners:
            if start in chosen:
                continue
            chosen[start] = bool(rng.integers(2))
            todo = [start]
            while todo:
                row = todo.pop()
                for other in partners[row]:
                    if other not in chosen:
                        chosen[other] = not chosen[row]
                        todo.append(other)
        keep = [i for i in range(len(clients)) if chosen.get(i, True)]
        return {k: [v[i] for i in keep] for k, v in split.items()}, clients[keep]

    @staticmethod
    def _result(catalog: ImageCatalog, split: dict) -> dict:
        ids = sorted(split)
        return dict(ids=ids, split=[split[s] for s in ids],
                    labels=[catalog.records[s].label for s in ids],
                    domains=[catalog.records[s].domain or "all" for s in ids],
                    clusters=list(ids))
