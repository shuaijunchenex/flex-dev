"""Pointwise paired seed × image intervals conditional on validation selections."""
from __future__ import annotations

import numpy as np

from .budget_analysis import Checkpoint


def _paired_accuracy(a: Checkpoint, b: Checkpoint, bootstrap: int, seed: int) -> dict:
    # Preserve each seed/image pair before resampling either axis. Cast to
    # float before subtraction because the stored indicators can be uint8.
    weights = np.asarray(a.run.test_weights, dtype=float)
    left = np.asarray([p.correct for p in a.points], dtype=float)
    right = np.asarray([p.correct for p in b.points], dtype=float)
    diff = left - right
    positive = weights > 0
    weights, diff = weights[positive], diff[:, positive]
    n_seeds, n_samples = diff.shape
    result = dict(difference=float(np.average(diff.mean(axis=0), weights=weights)),
                  ci_low=None, ci_high=None, bootstrap=0)
    if n_seeds < 2 or not bootstrap:
        result["status"] = "exploratory" if n_seeds < 2 else "bootstrap_disabled"
        return result

    rng = np.random.default_rng(seed)
    draws = np.empty(bootstrap)
    for start in range(0, bootstrap, 64):
        batch = min(64, bootstrap - start)
        seeds = rng.integers(n_seeds, size=(batch, n_seeds))
        images = rng.integers(n_samples, size=(batch, n_samples))
        sampled = np.take_along_axis(diff[seeds].mean(axis=1), images, axis=1)
        draws[start:start + batch] = np.average(sampled, axis=1, weights=weights[images])
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return dict(result, status="paired", ci_low=float(lower), ci_high=float(upper), bootstrap=bootstrap)


def compare(method_a: str, method_b: str, choices: dict[str, Checkpoint | None], budget: float,
            config: dict, cache: dict) -> dict:
    """Compare at the same budget, retaining missing and underfunded pairs."""
    row = dict(method_a=method_a, method_b=method_b, budget_kib_per_sample=budget)
    a, b = choices.get(method_a), choices.get(method_b)
    for side, method, choice in (("a", method_a, a), ("b", method_b, b)):
        if choice is None:
            row[f"status_{side}"] = "over_budget" if method in choices else "missing_method"
        else:
            row[f"status_{side}"] = "selected"
            row[f"op_{side}"] = choice.run.op
            row[f"epoch_{side}"] = choice.epoch
            row[f"kib_per_sample_{side}"] = choice.cost
            row[f"test_accuracy_{side}"] = choice.metrics()["test_accuracy"]
    if a is None or b is None:
        missing = method_a not in choices or method_b not in choices
        return dict(row, status="missing_method" if missing else "over_budget")

    # The same two checkpoints often win at several neighboring budgets.
    key = (a.run.op, a.epoch, b.run.op, b.epoch)
    if key not in cache:
        cache[key] = _paired_accuracy(a, b, config["bootstrap"], config["bootstrap_seed"])
    return dict(row, seed_count=len(a.points), **cache[key])
