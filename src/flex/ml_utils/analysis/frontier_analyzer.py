from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class FrontierPoint:
    family: str
    op: str
    epoch: int
    bytes: float              # per-client mean of the cumulative bytes, averaged over seeds
    val: float                # validation accuracy averaged over seeds
    test_correct: np.ndarray  # [seeds, test samples]
    test_nll: np.ndarray      # [seeds, test samples]

    def to_dict(self) -> dict:
        return dict(family=self.family, op=self.op, epoch=self.epoch, bytes=self.bytes, val=self.val,
                    test_acc=float(self.test_correct.mean()), test_ce=float(self.test_nll.mean()))


class FrontierAnalyzer:
    """
    " Byte-budget frontiers over a set of runs, and paired comparisons between selections.

    Every (family, op, checkpoint) is a point at the per-client mean of its cumulative bytes. Within
    a budget, the point with the best validation accuracy (averaged over seeds) is selected and
    reported on test. Comparisons resample training seeds and image clusters together.
    """

    def __init__(self, runs: list[dict], *, clusters=None, weights=None, bootstrap: int = 1000,
                 ci: float = 0.95, seed: int = 0):
        """
        " ``runs``: dicts with ``family``, ``op``, ``seed`` and ``checkpoints`` (``TrainingRecord``
        " checkpoints with per-sample test results)
        """
        by_key = defaultdict(dict)
        for run in runs:
            by_key[(run["family"], run["op"])][run["seed"]] = run["checkpoints"]
        seed_sets = [set(v) for v in by_key.values()]
        self.seeds = sorted(set.intersection(*seed_sets)) if seed_sets else []
        self.points: list[FrontierPoint] = []
        for (family, op), per_seed in sorted(by_key.items()):
            epochs = sorted(set.intersection(*[{c["epoch"] for c in per_seed[s]} for s in self.seeds]))
            for epoch in epochs:
                rows = [next(c for c in per_seed[s] if c["epoch"] == epoch) for s in self.seeds]
                self.points.append(FrontierPoint(
                    family=family, op=op, epoch=epoch,
                    bytes=float(np.mean([r["bytes"]["total"]["mean"] for r in rows])),
                    val=float(np.mean([r["val_acc"] for r in rows])),
                    test_correct=np.array([r["test_correct"] for r in rows], dtype=np.float64),
                    test_nll=np.array([r["test_nll"] for r in rows], dtype=np.float64)))
        n = self.points[0].test_correct.shape[1] if self.points else 0
        self.weights = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
        self.clusters = np.arange(n) if clusters is None else np.asarray(clusters)
        self.bootstrap, self.ci, self.rng_seed = bootstrap, ci, seed
        return

    def select(self, families, budget: float) -> FrontierPoint | None:
        families = {families} if isinstance(families, str) else set(families)
        feasible = [p for p in self.points if p.family in families and p.bytes <= budget]
        if not feasible:
            return None
        return max(feasible, key=lambda p: (p.val, -p.bytes))

    def frontier(self, families, budgets) -> list[dict]:
        out = []
        for budget in budgets:
            point = self.select(families, budget)
            out.append(dict(budget=budget, **(point.to_dict() if point else {})))
        return out

    def compare(self, a: FrontierPoint, b: FrontierPoint, metric: str = "acc") -> dict:
        """
        " ``A - B`` on test (accuracy, or CE when ``metric='ce'``) with a seed x cluster bootstrap interval
        """
        get = (lambda p: p.test_correct) if metric == "acc" else (lambda p: p.test_nll)
        diff = get(a) - get(b)
        w = self.weights

        def value(rows, cluster_weights):
            ww = w * cluster_weights
            return float((diff[rows].mean(0) * ww).sum() / ww.sum())

        point = value(np.arange(diff.shape[0]), np.ones_like(w))
        rng = np.random.default_rng(self.rng_seed)
        names, members = np.unique(self.clusters, return_inverse=True)
        draws = []
        for _ in range(self.bootstrap):
            counts = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[members]
            draws.append(value(rng.integers(0, diff.shape[0], diff.shape[0]), counts))
        tail = (1 - self.ci) / 2 * 100
        return dict(diff=point, ci=[float(np.percentile(draws, tail)), float(np.percentile(draws, 100 - tail))])

    @staticmethod
    def classify(comparison: dict, threshold: float, delta: float) -> str:
        """
        " For ``A - B``: ``superior`` (A better by at least ``threshold``, interval above 0),
        " ``noninferior`` (B not worse than A by more than ``delta``), otherwise ``inconclusive``
        """
        lo, hi = comparison["ci"]
        if comparison["diff"] >= threshold and lo > 0:
            return "superior"
        if hi < delta:
            return "noninferior"
        return "inconclusive"
