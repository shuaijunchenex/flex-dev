"""Choose a single operating point and epoch across all paired seeds."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import fsum

import numpy as np

from ..schema import Point, Run


@dataclass
class Checkpoint:
    """The same configuration and epoch, with points ordered by training seed."""

    run: Run
    points: tuple[Point, ...]

    @property
    def epoch(self):
        return self.points[0].epoch

    @property
    def val_accuracy(self):
        return fsum(p.val_accuracy for p in self.points) / len(self.points)

    @property
    def cost(self):
        return fsum(p.kib_per_sample for p in self.points) / len(self.points)

    @property
    def max_cost(self):
        return max(p.kib_per_sample for p in self.points)

    def metrics(self):
        # Point accuracy and NLL already use the split-specific sample weights.
        test = [p.test_accuracy for p in self.points]
        worst = [p.worst_domain_accuracy for p in self.points]
        return dict(
            method=self.run.method, family=self.run.family, op=self.run.op,
            progress_unit=self.run.progress_unit, epoch=self.epoch,
            kib_per_sample=self.cost, max_kib_per_sample=self.max_cost,
            val_accuracy=self.val_accuracy, test_accuracy=fsum(test) / len(test),
            test_accuracy_sd=float(np.std(test, ddof=1)) if len(test) > 1 else None,
            val_nll=fsum(p.val_nll for p in self.points) / len(test),
            test_nll=fsum(p.test_nll for p in self.points) / len(test),
            mean_worst_domain_accuracy=None if None in worst else fsum(worst) / len(worst),
        )


def candidate_groups(runs: list[Run]) -> dict[tuple[str, str], list[Checkpoint]]:
    """Prevent silent seed intersections, truncated trajectories and unpaired comparisons."""
    by_op = defaultdict(dict)
    seeds = sorted({r.seed for r in runs})
    for run in runs:
        if run.seed in by_op[run.op]:
            raise ValueError(f"Duplicate seed {run.seed} for {run.op}")
        if run.test_ids != runs[0].test_ids or not np.array_equal(run.test_weights, runs[0].test_weights):
            raise ValueError("Expected aligned test IDs and weights across all methods and seeds")
        by_op[run.op][run.seed] = run

    groups = defaultdict(list)
    for op, records in sorted(by_op.items()):
        if sorted(records) != seeds:
            raise ValueError(f"Incomplete seed set for {op}")
        run = records[seeds[0]]
        epochs = list(range(1, len(run.points) + 1))
        if not epochs or any([p.epoch for p in r.points] != epochs for r in records.values()):
            raise ValueError(f"Non-contiguous or mismatched epochs for {op}")
        checkpoints = [Checkpoint(run, points) for points in zip(*(records[s].points for s in seeds))]
        groups["op", op] = checkpoints
        groups["method", run.method].extend(checkpoints)
        groups["family", run.family].extend(checkpoints)
        groups["all", "all"].extend(checkpoints)
        if run.method != "r":
            groups["no_raw_image", "no_raw_image"].extend(checkpoints)
    return dict(groups)


def select(points: list[Checkpoint], budget: float) -> Checkpoint | None:
    """All seeds must fit. Test data never enters the tie-break."""
    feasible = (p for p in points if p.max_cost <= budget)
    return min(feasible, key=lambda p: (-p.val_accuracy, p.cost, p.epoch, p.run.op), default=None)


def report(scope: str, group: str, points: list[Checkpoint], choice: Checkpoint | None) -> dict:
    """Preserve group identifiers even when the requested operating point is infeasible."""
    run = points[0].run
    row = dict(scope=scope, group=group, seed_count=len(points[0].points),
               method=run.method if scope in ("op", "method") else None,
               family=run.family if scope in ("op", "method", "family") else None,
               op=run.op if scope == "op" else None)
    if choice is not None:
        row.update(choice.metrics())
    return row
