"""Validation, test and domain metrics from per-image predictions."""
from __future__ import annotations

import numpy as np

from ..schema import Point, Run, digest


class Evaluation:
    """Use a canonical image order so paired tests compare the same images."""

    def __init__(self, run: Run):
        ids = run.info["evaluation_ids"]
        splits = run.info["evaluation_split"]
        weights = np.asarray(run.info["evaluation_weights"], dtype=float)
        # The protocol reader validates uniqueness, alignment and weight support.
        self.weights = weights
        self.indices = {}
        self.domains = {}
        self.signature = digest(sorted(zip(ids, splits, weights.tolist())))
        for split in ("val", "test"):
            indices = np.array(sorted((i for i, s in enumerate(splits) if s == split), key=ids.__getitem__))
            self.indices[split] = indices
            # CameraCatalogLoader uses <domain>/<class>/<file>. In Imagenette
            # the first component is the split, so it cannot identify a domain.
            names = [ids[i].replace("\\", "/").split("/") for i in indices]
            if run.dataset != "imagenette_v2" and all(
                    len(parts) >= 3 and parts[0] not in {"", ".", ".."} for parts in names):
                groups = {}
                for parts, i in zip(names, indices):
                    groups.setdefault(parts[0], []).append(i)
                self.domains[split] = groups
        test = self.indices["test"]
        run.test_ids = tuple(ids[i] for i in test)
        run.test_weights = weights[test]

    def point(self, row: dict, cost: float) -> tuple[Point, list[dict]]:
        correct = np.asarray(row["correct"], dtype=float)
        nll = np.asarray(row["nll"], dtype=float)

        def mean(values, idx):
            return float(np.average(values[idx], weights=self.weights[idx]))

        domains = []
        for split, groups in self.domains.items():
            for domain, idx in groups.items():
                weight = float(self.weights[idx].sum())
                domains.append(dict(epoch=row["round"], split=split, domain=domain, samples=len(idx),
                                    weight=weight, accuracy=mean(correct, idx) if weight else None,
                                    nll=mean(nll, idx) if weight else None))
        by_domain = [d["accuracy"] for d in domains if d["split"] == "test"]
        worst = min(by_domain) if by_domain and None not in by_domain else None
        val, test = self.indices["val"], self.indices["test"]
        return Point(row["round"], cost, mean(correct, val), mean(correct, test),
                     mean(nll, val), mean(nll, test), correct[test], nll[test], worst), domains
