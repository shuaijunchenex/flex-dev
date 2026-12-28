"""Replay validation choices only. Historical digests have no per-image predictions."""
from collections import defaultdict
import json
from types import SimpleNamespace

import pytest
import yaml

from tools.audit.analysis.budget_analysis import Checkpoint, select
from tools.audit.config import REPO


SFL = REPO / "src/test/sfl"


def _federated(day):
    base = SFL / f"results_202612{day}/fl_baseline"
    rates = yaml.safe_load((base / "fl_baseline.learning_rates.yaml").read_text(encoding="utf-8"))
    curves = defaultdict(dict)
    with (base / "fl_baseline.runs_digest.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            dataset, condition, op, lr, seed = row["run"].split("/")
            if float(lr[2:]) != rates["learning_rates"][dataset][op]:
                continue
            series = row["series"]
            sent = list(series["bytes_per_client"].values())
            assert len(sent) == len(row["train_counts"])
            cumulative = 0
            series["bytes_total"] = []
            for increments in zip(*sent, strict=True):
                cumulative += sum(increments) / len(sent)
                series["bytes_total"].append(cumulative)
            curves[dataset, condition.replace("-5", ":5"), op][int(seed[4:])] = series
    return curves


def _points(curves, dataset, condition, divisor):
    for (name, scene, op), seeds in curves.items():
        if (name, scene) != (dataset, condition):
            continue
        assert sorted(seeds) == [1, 2, 3]
        for i in range(len(seeds[1]["val_acc"])):
            points = []
            for series in seeds.values():
                val = series["val_acc"][i]
                if dataset.startswith("office_home_mc"):
                    # Six-digit archives can break exact ties on the 520-image validation set.
                    assert abs(val * 520 - round(val * 520)) < 0.00028
                    val = round(val * 520) / 520
                points.append(SimpleNamespace(epoch=i + 1, val_accuracy=val,
                                              kib_per_sample=series["bytes_total"][i] / divisor))
            yield Checkpoint(SimpleNamespace(op=op), tuple(points))


@pytest.mark.parametrize("dataset", ["office_mc", "office_home_mc"])
def test_archived_kc4_validation_selections(dataset):
    base = SFL / "results_20261210/risk_fl_baseline" / f"config_fl_{dataset}"
    archive = json.loads(base.with_suffix(".frontier_pilot.summary.json").read_text(encoding="utf-8"))
    split = defaultdict(dict)
    with base.with_suffix(".runs_digest.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            job = row["job"]
            if job["family"] == "T" and "/T/" in row["name"]:  # Exclude learning-rate trials.
                split[dataset, job["condition"], job["op"]][job["seed"]] = row["checkpoints"]
    fl = _federated(10)
    budgets = dict(zip(archive["budgets"], archive["budgets_kb_per_sample"], strict=True))
    divisor = archive["budgets"][0] / archive["budgets_kb_per_sample"][0]
    assert len(archive["kc4"]) == 33
    for cell in archive["kc4"]:
        for side, curves in (("a", fl), ("b", split)):
            points = list(_points(curves, dataset, cell["condition"], divisor))
            best = select(points, budgets[cell["budget"]])
            assert (best.run.op, best.epoch) == (cell[side]["op"], cell[side]["epoch"])


def test_archived_client_scaling_validation_selections():
    fl = _federated(11)
    expected = {4: (56, 55), 16: (60, 52), 64: (59, 59), 128: (57, 49)}
    for clients, epochs in expected.items():
        dataset = "office_home_mc" + (str(clients) if clients > 4 else "")
        for condition, epoch in zip(("clean", "noise:5"), epochs):
            points = _points(fl, dataset, condition, 2080 * 1024 / clients)
            best = select([p for p in points if p.run.op == "lora-r8"], float("inf"))
            assert best.epoch == epoch
            assert best.cost == pytest.approx(epoch * clients * 925956 / (2080 * 1024))
