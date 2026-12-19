"""Budget, first-passage and paired reports for one matched scenario."""
from __future__ import annotations

from ..schema import Run
from .budget_analysis import candidate_groups, report, select
from .paired_comparison import compare
from .target_analysis import target_row


def analyze(runs: list[Run], config: dict) -> tuple[list[dict], list[dict], list[dict]]:
    if not runs:
        return [], [], []
    groups = candidate_groups(runs)
    budgets, targets, comparisons = [], [], []
    cache = {}
    for budget in config["budgets_kib_per_sample"]:
        choices = {}
        for (scope, name), points in groups.items():
            point = select(points, budget)
            if scope == "method":
                choices[name] = point
            budgets.append(dict(**report(scope, name, points, point), budget_kib_per_sample=budget,
                                status="selected" if point else "over_budget"))
        for left, right in config["comparisons"]:
            comparisons.append(compare(left, right, choices, budget, config, cache))

    thresholds = config["targets"]
    for target in thresholds.get(runs[0].condition, thresholds.get("*", [])):
        for (scope, name), points in groups.items():
            targets.append(target_row(scope, name, points, target, config["consecutive"]))
    return budgets, targets, comparisons
