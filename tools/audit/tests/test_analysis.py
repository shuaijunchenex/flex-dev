"""Matched validation selection and budget comparisons without training dependencies."""
from pathlib import Path

import numpy as np
import pytest

from tools.audit.analysis import analyze
from tools.audit.schema import Point, Run


def _config(**kwargs):
    config = dict(budgets_kib_per_sample=[1, 2, 3, 4], targets={"*": [0.6]}, consecutive=1,
                  comparisons=[], bootstrap=128, bootstrap_seed=17)
    return dict(config, **kwargs)


def _run(method="fedit", seed=1, variant="", val=(0.5, 0.7), cost=(1, 2), correct=None):
    info = dict(seed=seed, data_loader={"condition": "clean"})
    roles = {"client_yaml": {}, "server_yaml": {}}
    run = Run(Path("."), Path("sample.yaml"), "", roles, info, method, variant, [], [])
    run.test_ids = ("a", "b", "ignored")
    run.test_weights = np.array([1.0, 3.0, 0.0])
    for i, (accuracy, kib) in enumerate(zip(val, cost)):
        scores = np.asarray(correct[i] if correct else [1, 0, 1], dtype=np.uint8)
        test_accuracy = float(np.average(scores, weights=run.test_weights))
        run.points.append(Point(i + 1, kib, accuracy, test_accuracy, 1 - accuracy, 1 - test_accuracy,
                                scores, 1 - scores))
    return run


def _find(rows, **kwargs):
    matches = [row for row in rows if all(row[k] == v for k, v in kwargs.items())]
    assert len(matches) == 1
    return matches[0]


def test_budget_uses_common_epoch_and_requires_every_seed_to_fit():
    # At a budget of 3 the second epoch fits on average but exceeds the limit on seed 2.
    runs = [_run(seed=1, val=(0.9, 0.8), correct=[[1, 1, 1], [1, 0, 0]]),
            _run(seed=2, val=(0.3, 0.75), cost=(2, 4), correct=[[1, 1, 1], [0, 1, 0]])]
    budgets, _, _ = analyze(runs, _config())
    points = [p for p in budgets if p["scope"] == "method"]
    assert points[0]["status"] == "over_budget"
    assert [p["epoch"] for p in points[1:]] == [1, 1, 2]
    best = points[-1]
    assert best["val_accuracy"] == pytest.approx(0.775)
    assert best["test_accuracy"] == 0.5
    assert best["kib_per_sample"] == 3 and best["max_kib_per_sample"] == 4
    assert best["test_accuracy_sd"] == pytest.approx(np.std([0.25, 0.75], ddof=1))


def test_tie_break_and_raw_image_constraint():
    runs = [_run("randtopk", variant="expensive", cost=(2, 3)),
            _run("randtopk", variant="cheap"),
            _run("r", val=(0.9, 0.9), cost=(1, 1))]
    budgets, _, _ = analyze(runs, _config(budgets_kib_per_sample=[4]))
    assert _find(budgets, scope="method", group="randtopk")["op"] == runs[1].op
    assert _find(budgets, scope="family", group="SFL")["op"] == runs[1].op
    assert _find(budgets, scope="no_raw_image")["op"] == runs[1].op
    best = _find(budgets, scope="all")
    assert best["method"] == "r" and best["epoch"] == 1 and best["progress_unit"] == "server_epoch"


def test_target_requires_consecutive_points_of_one_op_and_counts_confirmation_epoch():
    runs = [_run("randtopk", variant="one", val=(0.5, 0.8)),
            _run("randtopk", variant="two", val=(0.7, 0.5)),
            _run("splitfed", val=(0.5, 0.7, 0.6), cost=(1, 2, 3))]
    _, targets, _ = analyze(runs, _config(consecutive=2, targets={"clean": [0.6], "*": [1]}))
    miss = _find(targets, scope="method", group="randtopk")
    assert miss["status"] == "unreached" and miss["best_val_accuracy"] == 0.8
    assert miss["observed_epochs"] == 2 and miss["observed_kib_per_sample"] == 2
    hit = _find(targets, scope="family", group="SFL")
    assert hit["status"] == "reached" and hit["epoch"] == 3 and hit["kib_per_sample"] == 3


def test_target_uses_first_qualifying_epoch_and_lowest_mean_cost_across_methods():
    runs = [_run("fedit", val=(0.9, 0.8), cost=(4, 8)),
            _run("f", val=(0.3, 0.6, 0.8), cost=(2, 2, 2))]
    _, targets, _ = analyze(runs, _config())
    hit = _find(targets, scope="all")
    assert hit["method"] == "f" and hit["epoch"] == 2 and hit["kib_per_sample"] == 2


def test_paired_bootstrap_is_weighted_seed_aligned_and_deterministic():
    # uint8 subtraction would overflow. The last test image has weight zero.
    runs = [_run(m, s, correct=[[0, 0, 0], score]) for m, s, score in (
        ("fedit", 1, [1, 0, 0]), ("ffa_lora", 2, [0, 1, 1]),
        ("fedit", 2, [0, 1, 1]), ("ffa_lora", 1, [0, 1, 1]))]
    config = _config(comparisons=[["fedit", "ffa_lora"]])
    _, _, rows = analyze(runs, config)
    assert rows == analyze(list(reversed(runs)), config)[2]
    point = rows[-1]
    assert point["status"] == "paired" and point["seed_count"] == 2
    assert point["difference"] == point["test_accuracy_a"] - point["test_accuracy_b"] == -0.25
    assert -1 <= point["ci_low"] < point["difference"] < point["ci_high"] <= 1
    assert point["ci_low"] == rows[-2]["ci_low"] and point["ci_high"] == rows[-2]["ci_high"]


def test_identical_paired_predictions_have_zero_variance():
    runs = [_run(m, seed, correct=[[1, seed % 2, 0]] * 2)
            for m in ("fedit", "ffa_lora") for seed in (1, 2)]
    _, _, rows = analyze(runs, _config(comparisons=[["fedit", "ffa_lora"]]))
    assert all(p["ci_low"] == p["ci_high"] == p["difference"] == 0.0 for p in rows)


def test_unavailable_pairs_and_single_seed_emit_explicit_status():
    runs = [_run("fedit"), _run("randtopk", cost=(2, 4))]
    _, _, rows = analyze(runs, _config(comparisons=[["fedit", "randtopk"], ["fedavg", "fedit"]]))
    assert rows[0]["status"] == rows[0]["status_b"] == "over_budget"
    assert rows[1]["status"] == rows[1]["status_a"] == "missing_method"
    assert rows[2]["status"] == "exploratory" and rows[2]["ci_low"] is None


def test_zero_bootstrap_omits_intervals():
    runs = [_run(m, s) for m in ("fedit", "fedavg") for s in (1, 2)]
    _, _, rows = analyze(runs, _config(comparisons=[["fedavg", "fedit"]], bootstrap=0))
    assert all(p["status"] == "bootstrap_disabled" and p["ci_high"] is None for p in rows)


@pytest.mark.parametrize("problem", ["duplicates", "missing_seed", "short", "wrong_ids", "wrong_weights"])
def test_reject_incompatible_curves(problem):
    runs = [_run(seed=1), _run(seed=2)]
    if problem == "duplicates":
        runs.append(_run(seed=1))
    elif problem == "missing_seed":
        runs.append(_run(method="splitfed"))
    elif problem == "short":
        runs[1].points.pop()
    elif problem == "wrong_ids":
        runs[1].test_ids = tuple(reversed(runs[1].test_ids))
    else:
        runs[1].test_weights[0] += 1
    with pytest.raises(ValueError):
        analyze(runs, _config())
