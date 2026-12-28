from __future__ import annotations

import json

from flex.ml_utils import console

from .job_runner import JobRunner
from .real_decomposer import RealDecomposer
from .run_store import RunStore


class RealDataCheck:
    """
    " Real-data check (and pretraining overlap): are the real-data estimates plausible and stable?

    For each condition, every representation's terms come from ensembled, calibrated estimators with
    the reference chosen on validation among all candidates (``RealDecomposer.condition``). Checks:

    - non-negative: mismatch, conflict and information are not significantly negative;
    - converged: every estimator run picked an epoch early enough that training longer would not change it;
    - capacity: group estimators with a hidden head layer (and new seeds) move the CE by less than ``stability_tol``.

    The pretraining-overlap check runs the same class on other datasets and reports the information term of each.
    """

    TITLES = {"real_data_check": "Real-data check", "pretraining_overlap": "Pretraining overlap"}

    def __init__(self, sections: dict, store: RunStore, runner: JobRunner, *, key: str = "real_data_check"):
        self.key = key
        self.cfg = sections.get("validation", {}).get(key, {})
        self.lr = sections.get("validation", {}).get("lr", {})
        decomposition = sections.get("decomposition", {})
        self.decomposer = RealDecomposer(runner, bootstrap=int(decomposition.get("bootstrap", 1000)),
                                         ci=float(decomposition.get("ci", 0.95)),
                                         estimators=sections.get("validation", {}).get("estimators"))
        self.runner, self.store = runner, store
        return

    def lr_for(self, family: str, op: str) -> float:
        # The frontier pilot's learning rates when it ran, so this check and theory match share every estimator run
        lrs = self._learning_rates()
        key = {"frozen_features": f"frozen_features:{op.split('-')[0]}", "raw_images": "raw_images",
               "reference_images": "raw_images"}.get(family)
        if key in lrs:
            return float(lrs[key])
        value = self.lr.get(family, 3e-4)
        if isinstance(value, dict):
            entry = op.split("-")[0]
            return float(value.get(entry, value.get("default", 1e-3)))
        return float(value)

    def _learning_rates(self) -> dict:
        path = self.store.root / "frontier_pilot" / "learning_rates.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def _capacity(self, dataset: str, condition: str, target: str) -> dict:
        """
        " Shift of every group estimator's weighted test CE when its head gets a hidden layer (new seeds)
        """
        capacity = self.cfg.get("capacity", {})
        bigger = {"head_hidden": int(capacity.get("head_hidden", 1280))}
        seeds = [int(s) for s in capacity.get("seeds", [201, 202, 203])]
        bundle = self.runner.builders[dataset].bundle(condition, target=target)
        shifts = {}
        for family, op in [r.split(":", 1) for r in self.cfg["representations"]] + [("reference_images", "raw")]:
            lr = self.lr_for(family, op)
            base = self.decomposer.estimator(dataset, family, op, condition, lr, "group", target)
            wide = self.decomposer.estimator(dataset, family, op, condition, lr, "group", target, trainer=bigger, seeds=seeds)
            weights = bundle.eval_weights.numpy()[base["ids"]]
            shifts[f"{family}:{op}"] = abs(RealDecomposer.weighted_mean(wide, weights)
                                           - RealDecomposer.weighted_mean(base, weights))
        return shifts

    def run(self) -> dict:
        conditions, passed = [], True
        tol = float(self.cfg.get("stability_tol", 0.02))
        target = self.cfg.get("target", "source")
        for dataset in self.cfg["datasets"]:
            for condition in self.cfg["conditions"]:
                result = self.decomposer.condition(dataset, condition, self.cfg["representations"], self.lr_for, target)
                result["dataset"] = dataset
                negative = any(any(row["significantly_negative"].values()) for row in result["rows"])
                result["capacity"] = self._capacity(dataset, condition, target) if self.cfg.get("check_capacity", True) else {}
                result["checks"] = dict(non_negative=not negative, converged=not result["unconverged"],
                                        capacity=all(v < tol for v in result["capacity"].values()))
                passed &= all(result["checks"].values())
                conditions.append(result)
                for row in result["rows"]:
                    t = row["terms"]
                    console.out(f"[{self.key}] {dataset} {condition} {row['family']}:{row['op']} information "
                                f"{t['information']:.3f} conflict {t['conflict']:.3f} mismatch {t['mismatch']:.3f}")
        summary = dict(passed=bool(passed), conditions=conditions)
        self.store.write_json(f"{self.key}/summary.json", summary)
        self.store.write_text(f"{self.key}/report.md", self._report(summary))
        return summary

    def _report(self, summary: dict) -> str:
        lines = [f"# {self.TITLES.get(self.key, self.key)}", "", f"passed: **{summary['passed']}**", "",
                 "Estimators: ensembles of independent seeds, temperature-calibrated; raw images and the reference with "
                 "augmentation like their deployed models, frozen features without; the reference is the candidate "
                 "with the lowest validation CE.", "",
                 "| dataset | condition | representation | information (4) | conflict (3) | mismatch (2) | irreducible |",
                 "|---|---|---|---|---|---|---:|"]
        for result in summary["conditions"]:
            for row in result["rows"]:
                t = row["terms"]

                def cell(name):
                    lo, hi = t["ci"].get(name, [float("nan")] * 2)
                    return f"{t[name]:.3f} [{lo:.3f}, {hi:.3f}]"
                lines.append(f"| {result['dataset']} | {result['condition']} | {row['family']}:{row['op']} | "
                             f"{cell('information')} | {cell('conflict')} | {cell('mismatch')} | {t['irreducible']:.3f} |")
        lines += ["", "| dataset | condition | reference | non-negative | converged | capacity | max capacity shift |",
                  "|---|---|---|---|---|---|---:|"]
        for result in summary["conditions"]:
            c = result["checks"]
            shift = max(result["capacity"].values()) if result["capacity"] else float("nan")
            lines.append(f"| {result['dataset']} | {result['condition']} | {result['reference']} | {c['non_negative']} | "
                         f"{c['converged']} | {c['capacity']} | {shift:.3f} |")
        lines += ["", "Augmentation of group estimators (frozen features: uploaded augmented views; gain > 0 means "
                  "augmentation lowers the CE; the decomposition uses the setting marked used):", "",
                  "| dataset | condition | representation | unaugmented CE | augmented CE | augmentation gain | used |",
                  "|---|---|---|---:|---:|---:|---|"]
        for result in summary["conditions"]:
            for g in result["augmentation"]:
                used = "augmented" if g["estimator_augmented"] else "unaugmented"
                lines.append(f"| {result['dataset']} | {g['condition']} | {g['family']}:{g['op']} | "
                             f"{g['unaugmented_group_ce']:.3f} | {g['augmented_group_ce']:.3f} | "
                             f"{g['augmentation_gain']:+.3f} | {used} |")
        unconverged = sorted({n for r in summary["conditions"] for n in r["unconverged"]})
        if unconverged:
            lines += ["", "Runs whose best epoch is late in training (train longer):", ""] + [f"- `{n}`" for n in unconverged]
        # The gap between frozen features and the whole network is what pretraining overlap compares across datasets
        lines += ["", "Validation CE of every reference candidate (lower is better):", "",
                  "| dataset | condition | candidate | validation CE |", "|---|---|---|---:|"]
        for result in summary["conditions"]:
            for name, ce in sorted(result["reference_val_ce"].items(), key=lambda kv: kv[1]):
                lines.append(f"| {result['dataset']} | {result['condition']} | {name} | {ce:.3f} |")
        return "\n".join(lines) + "\n"
