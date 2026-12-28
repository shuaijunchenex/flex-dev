"""YAML settings for offline analysis. All paths are relative to the analysis YAML."""
from __future__ import annotations

import math
from pathlib import Path

import yaml

METHODS = ("fedavg", "fedit", "ffa_lora", "splitfed", "randtopk", "splitlora", "local_loss", "f", "r")
REPO = Path(__file__).resolve().parents[2]


def _check_list(name, values, valid):
    if not isinstance(values, list) or not all(valid(x) for x in values) or len(set(values)) != len(values):
        raise ValueError(f"Expected a list of distinct valid values for {name}")


def load_config(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = dict(
        inputs=[], output=str(REPO.parent / "chatgpt_output/flex_audit_20261213/reports"),
        dataset=None, clients=[], conditions=[], methods=[], seeds=[], training_dtype=None,
        include_controls=False, learning_rates=[], cuts=[], ratios=[], budgets_kib_per_sample=[2 ** i for i in range(13)],
        targets={"clean": [0.4, 0.5, 0.6], "noise:5": [0.2, 0.3, 0.4]}, consecutive=1,
        bootstrap=1000, bootstrap_seed=1, comparisons=[], theory={})
    if not isinstance(raw, dict) or set(raw) - defaults.keys():
        raise ValueError(f"Expected a mapping with known settings: {', '.join(defaults)}")
    config = {**defaults, **raw}
    if (not isinstance(config["inputs"], list) or not isinstance(config["output"], str)
            or not config["output"].strip() or type(config["include_controls"]) is not bool):
        raise ValueError("Invalid inputs, output or include_controls")
    if config["dataset"] is not None and not isinstance(config["dataset"], str):
        raise ValueError("dataset must be a catalog name")
    if config["training_dtype"] not in (None, "fp16", "bf16", "fp32", "unknown"):
        raise ValueError("Unknown training_dtype")
    for key in ("bootstrap", "bootstrap_seed", "consecutive"):
        if type(config[key]) is not int or config[key] < int(key == "consecutive"):
            raise ValueError(f"Invalid {key}")
    if config["bootstrap"] == 1:
        raise ValueError("Use bootstrap=0 to disable intervals, or at least two resamples")
    _check_list("clients", config["clients"], lambda x: type(x) is int and x > 0)
    _check_list("seeds", config["seeds"], lambda x: type(x) is int and x >= 0)
    _check_list("methods", config["methods"], lambda x: x in METHODS)
    _check_list("conditions", config["conditions"], lambda x: isinstance(x, str) and bool(x))
    _check_list("learning_rates", config["learning_rates"],
                lambda x: type(x) in (float, int) and math.isfinite(x) and x > 0)
    _check_list("cuts", config["cuts"], lambda x: x in ("E1", "E2", "E3", "E4", "E5"))
    _check_list("ratios", config["ratios"], lambda x: type(x) in (float, int) and 0 < x <= 1)
    _check_list("budgets_kib_per_sample", config["budgets_kib_per_sample"],
                lambda x: type(x) in (float, int) and math.isfinite(x) and x > 0)
    if not isinstance(config["targets"], dict):
        raise ValueError("targets must map conditions to accuracy thresholds")
    for condition, targets in config["targets"].items():
        _check_list(f"targets.{condition}", targets, lambda x: type(x) in (float, int) and 0 <= x <= 1)
    if not isinstance(config["comparisons"], list) or any(
            not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1] or any(m not in METHODS for m in pair)
            for pair in config["comparisons"]):
        raise ValueError("comparisons must be pairs of distinct method names")
    keys = {"n_train", "clients", "num_classes", "image_size", "rank", "local_epochs", "cuts", "ratios", "views"}
    if not isinstance(config["theory"], dict) or set(config["theory"]) - keys:
        raise ValueError(f"Unknown theory setting. Allowed: {sorted(keys)}")
    return config
