"""First confirmed validation target on each trajectory, then minimum mean cost."""
from __future__ import annotations

from itertools import groupby

from .budget_analysis import Checkpoint, report


def target_row(scope: str, group: str, points: list[Checkpoint], target: float, consecutive: int) -> dict:
    hits = []
    # candidate_groups keeps trajectories contiguous and ordered by epoch. Never
    # carry a successful validation streak across e.g. two RandTopk ratios.
    for _, trajectory in groupby(points, key=lambda p: p.run.op):
        streak = 0
        for point in trajectory:
            streak = streak + 1 if point.val_accuracy >= target else 0
            if streak == consecutive:
                hits.append(point)
                break
    choice = min(hits, key=lambda p: (p.cost, p.epoch, -p.val_accuracy, p.run.op), default=None)
    return dict(
        **report(scope, group, points, choice),
        target=target, consecutive=consecutive, status="reached" if choice else "unreached",
        best_val_accuracy=max(p.val_accuracy for p in points),
        observed_epochs=max(p.epoch for p in points),
        observed_kib_per_sample=max(p.cost for p in points),
    )
