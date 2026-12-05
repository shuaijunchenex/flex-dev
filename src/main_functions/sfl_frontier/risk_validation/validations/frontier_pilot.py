from __future__ import annotations

import math

import numpy as np

from flex.ml_utils import console
from flex.sfl.analysis import FrontierAnalyzer
from flex.sfl.models.split_mobilenetv2 import NNModel_SplitMobileNetV2

from .job_runner import JobRunner
from .real_decomposer import RealDecomposer
from .run_store import RunStore


class FrontierPilot:
    """
    " Frontier pilot: does the byte-budget frontier have regimes (H3, H4)? Pre-registered rules of the pilot.

    Learning rates are chosen on clean validation accuracy per family and entry or variant; the
    main runs then cover every condition, operating point and seed. Per condition, budgets in KB per
    training sample are turned into per-client bytes, and the key comparisons KC1-KC3 are classified
    as superior / noninferior / inconclusive with Bonferroni-adjusted seed x cluster intervals.
    """

    FAMILIES = ("F", "R", "T")
    P1_TOLERANCE = 0.05

    def __init__(self, sections: dict, store: RunStore, runner: JobRunner):
        self.cfg = sections.get("validation", {}).get("frontier_pilot", {})
        self.sections, self.store, self.runner = sections, store, runner
        self.dataset = self.cfg["dataset"]
        self.builder = runner.builders[self.dataset]
        return

    ########################################
    # Jobs

    def _job(self, family, op, condition, seed, lr, *, trainer=None, compression=None, tag=None):
        job = RealDecomposer.job(self.dataset, family if tag is None else tag, op, condition, seed, lr, "deployed",
                                 self.cfg.get("target", "source"), trainer, compression, prefix="frontier_pilot/")
        job["family"] = family
        return job

    def _variants(self) -> dict:
        """
        " ``t_variants`` is a list (so a smoke override replaces it): ``{name, method, ...}`` per variant
        """
        return {v["name"]: {k: x for k, x in v.items() if k != "name"} for v in self.cfg["t_variants"]}

    def select_learning_rates(self) -> dict:
        grid, seed, chosen = self.cfg["lr_grid"], int(self.cfg.get("lr_seed", 1)), {}

        def best(jobs):
            scores = []
            for job in jobs:
                record = self.runner.run(job)
                scores.append((JobRunner.best_checkpoint(record, "val_acc")["val_acc"], -job["lr"], job["lr"]))
            return max(scores)[2]

        entries = sorted({op.split("-")[0] for op in self.cfg["f_ops"]})
        for entry in entries:
            values = grid.get(f"F_{entry}", grid["F"])
            chosen[f"F:{entry}"] = best([self._job("F", f"{entry}-b8", "clean", seed, lr, tag="lr-F") for lr in values])
        chosen["R"] = best([self._job("R", self.cfg["r_lr_op"], "clean", seed, lr, tag="lr-R") for lr in grid["R"]])
        for name, compression in self._variants().items():
            chosen[f"T:{name}"] = best([self._job("T", name, "clean", seed, lr, compression=compression, tag="lr-T")
                                        for lr in grid["T"]])
        self.store.write_json("frontier_pilot/learning_rates.json", chosen)
        return chosen

    def main_jobs(self, lrs: dict) -> list[dict]:
        jobs = []
        noaug = {"augment": False}
        for condition in self.cfg["conditions"]:
            for seed in self.cfg["seeds"]:
                for op in self.cfg["f_ops"]:
                    jobs.append(self._job("F", op, condition, seed, lrs[f"F:{op.split('-')[0]}"]))
                for op in self.cfg["r_ops"]:
                    jobs.append(self._job("R", op, condition, seed, lrs["R"]))
                for op in self.cfg.get("r_noaug", []):
                    jobs.append(self._job("R", op, condition, seed, lrs["R"], trainer=noaug, tag="R-noaug"))
                for name, compression in self._variants().items():
                    jobs.append(self._job("T", name, condition, seed, lrs[f"T:{name}"], compression=compression))
                if self.cfg.get("t_noaug", True):
                    jobs.append(self._job("T", "none", condition, seed, lrs["T:none"], trainer=noaug,
                                          compression=self._variants()["none"], tag="T-noaug"))
        return jobs

    ########################################
    # Analysis

    def _runs(self, jobs: list[dict], condition: str) -> list[dict]:
        out = []
        for job in jobs:
            if job["condition"] != condition:
                continue
            record = self.runner.run(job)
            family = job["name"].split("/")[3]  # F, R, T, R-noaug or T-noaug
            out.append(dict(family=family, op=job["op"], seed=job["seed"], checkpoints=record["checkpoints"],
                            clusters=record["test_clusters"], ids=record["test_ids"]))
        return out

    def _budgets(self) -> list[float]:
        n_train = max(len(self.builder.bundle("clean").indices("train", c)) for c in set(self.builder.clients))
        return [kb * 1024 * n_train for kb in self.cfg["budgets_kb_per_sample"]]

    def _classify_cells(self, analyzer, cells, a_family, b_family, threshold):
        if not cells:
            return []
        analyzer.ci = 1 - float(self.cfg.get("alpha", 0.05)) / len(cells)
        out = []
        for condition, budget in cells:
            a, b = analyzer[condition].select(a_family, budget), analyzer[condition].select(b_family, budget)
            analyzer[condition].ci = analyzer.ci
            comparison = analyzer[condition].compare(a, b)
            status = FrontierAnalyzer.classify(comparison, threshold, float(self.cfg.get("delta", 0.01)))
            out.append(dict(condition=condition, budget=budget, a=a.to_dict(), b=b.to_dict(), **comparison,
                            status=status))
        return out

    def analyze(self, jobs: list[dict]) -> dict:
        budgets = self._budgets()
        analyzers = _Analyzers()
        frontiers = {}
        for condition in self.cfg["conditions"]:
            runs = self._runs(jobs, condition)
            analyzers[condition] = FrontierAnalyzer(runs, clusters=runs[0]["clusters"],
                                                    bootstrap=int(self.cfg.get("bootstrap", 1000)))
            frontiers[condition] = {fam: analyzers[condition].frontier(fam, budgets)
                                    for fam in ("F", "R", "T", "R-noaug", "T-noaug")}
            frontiers[condition]["unconstrained"] = analyzers[condition].frontier(self.FAMILIES, budgets)
            frontiers[condition]["privacy"] = analyzers[condition].frontier(("F", "T"), budgets)

        def feasible(condition, budget, *families):
            return all(analyzers[condition].select(f, budget) is not None for f in families)

        kc1_max = float(self.cfg.get("kc1_max_kb_per_sample", 1.0))
        # A run over a subset of conditions (sharded across processes) may not include clean.
        kc1_cells = [("clean", b) for b, kb in zip(budgets, self.cfg["budgets_kb_per_sample"])
                     if kb <= kc1_max and feasible("clean", b, "F", "R")] if "clean" in analyzers else []
        kc2_cells = [(c, b) for c in self.cfg["strong"] if c in analyzers for b in budgets if feasible(c, b, "T", "F")]
        kc3_cells = kc2_cells
        threshold = float(self.cfg.get("threshold", 0.02))
        kc1 = self._classify_cells(analyzers, kc1_cells, "F", "R", threshold)
        kc2 = self._classify_cells(analyzers, kc2_cells, "T", ("F", "R"), threshold)
        kc3 = self._classify_cells(analyzers, kc3_cells, "T", "F", float(self.cfg.get("h4_threshold", 0.05)))

        h3 = self._status([c["status"] for c in kc2], fail_if_any="superior", hold_if_all="noninferior")
        h4 = self._status([c["status"] for c in kc3], hold_if_any="superior", fail_if_all="noninferior")
        outcome = self._outcome(h3, h4)
        winners = {name: sorted({row["family"] for c in self.cfg["conditions"] for row in frontiers[c][name] if row.get("family")})
                   for name in ("unconstrained", "privacy")}
        no_go = all(len(v) <= 1 for v in winners.values())
        summary = dict(budgets=budgets, budgets_kb_per_sample=self.cfg["budgets_kb_per_sample"], kc1=kc1, kc2=kc2,
                       kc3=kc3, h3=h3, h4=h4, outcome="No-go" if no_go else outcome, frontier_winners=winners,
                       byte_model=self._byte_model(jobs), frontiers=frontiers)
        self.store.write_json("frontier_pilot/summary.json", summary)
        self.store.write_text("frontier_pilot/report.md", self._report(summary))
        return summary

    @staticmethod
    def _status(states, *, fail_if_any=None, hold_if_all=None, hold_if_any=None, fail_if_all=None) -> str:
        if not states:
            return "untested"
        if fail_if_any and fail_if_any in states:
            return "fails"
        if hold_if_any and hold_if_any in states:
            return "holds"
        if hold_if_all and all(s == hold_if_all for s in states):
            return "holds"
        if fail_if_all and all(s == fail_if_all for s in states):
            return "fails"
        return "uncertain"

    @staticmethod
    def _outcome(h3: str, h4: str) -> str:
        if "uncertain" in (h3, h4) or "untested" in (h3, h4):
            return "add seeds"
        if h3 == "holds" and h4 == "holds":
            return "O1 Go"
        if h3 == "fails" and h4 == "holds":
            return "O2 Go"
        if h3 == "holds" and h4 == "fails":
            return "O3"
        return "inconsistent"

    def _byte_model(self, jobs: list[dict]) -> list[dict]:
        """
        " P1: measured per-sample per-epoch activation + gradient bytes of each T variant against the nominal
        " formula (before entropy coding). The second epoch is used when there is one: the first holds the
        " channel method's initial full-activation calibration.
        """
        entry = self.sections.get("nn_model", {}).get("t_cut_entry", "E3")
        shape = NNModel_SplitMobileNetV2.cut_shape(entry, int(self.builder.cfg.get("size", 224)))
        d, channels = math.prod(shape), shape[0]
        n_train = sum(1 for s in self.builder.split["split"] if s == "train")
        kinds = ("sample", "grad", "calib")
        rows = []
        for name, c in self._variants().items():
            job = next((j for j in jobs if j["op"] == name and j["condition"] == "clean" and j["name"].split("/")[3] == "T"), None)
            if job is None:
                continue
            checkpoints = self.runner.run(job)["checkpoints"]
            totals = [sum(cp["bytes_by_kind"].get(k, 0) for k in kinds) for cp in checkpoints[:2]]
            measured = (totals[1] - totals[0] if len(totals) > 1 else totals[0]) / n_train
            method = c.get("method", "none")
            if method == "none":
                nominal = 2 * d * (2 if c.get("value_dtype", "bf16") == "bf16" else 4)
            elif method == "quant":
                nominal = 2 * math.ceil(d * c.get("bits", 8) / 8)
            elif method == "rand_topk":
                k = math.ceil(c["ratio"] * d)
                vb = c.get("value_bits", 8)
                nominal = 2 * math.ceil(k * vb / 8) + min(math.ceil(d / 8), math.ceil(k * math.ceil(math.log2(d)) / 8))
            else:
                kept = math.ceil(c["ratio"] * channels) / channels
                nominal = 2 * math.ceil(kept * d * c.get("value_bits", 8) / 8)
            rows.append(dict(variant=name, measured=measured, nominal=nominal, ratio=measured / nominal,
                             exact=method == "none",
                             # Entropy coding makes the nominal formula an upper bound for compressed variants
                             passed=abs(measured / nominal - 1) <= self.P1_TOLERANCE if method == "none"
                             else measured <= nominal * (1 + self.P1_TOLERANCE)))
        return rows

    @staticmethod
    def _reading(c: dict) -> str:
        """
        " The winner of one key comparison in words: ``noninferior`` is stated from B's side
        """
        a, b = c["a"]["family"], c["b"]["family"]
        return {"superior": f"{a} better", "noninferior": f"{b} not worse", "inconclusive": "undecided"}[c["status"]]

    def _report(self, s: dict) -> str:
        kb = s["budgets_kb_per_sample"]

        def budget_kb(budget):
            return kb[s["budgets"].index(budget)]

        lines = ["# Frontier pilot", "", f"outcome: **{s['outcome']}** (H3 {s['h3']}, H4 {s['h4']})", "",
                 f"frontier winners: unconstrained {s['frontier_winners']['unconstrained']}, "
                 f"privacy {s['frontier_winners']['privacy']}", "",
                 "Status: superior = A better by the threshold; noninferior = B not worse than A by more than delta; "
                 "the reading column states it in words.", ""]
        for title, key in (("KC1 clean: F vs R (A = F)", "kc1"), ("KC2 strong: T vs best of F, R (A = T)", "kc2"),
                           ("KC3 strong, privacy: T vs F (A = T)", "kc3")):
            lines += [f"## {title}", "", "| condition | KB/sample | A (op, acc) | B (op, acc) | A - B | CI | status | reading |",
                      "|---|---:|---|---|---:|---|---|---|"]
            for c in s[key]:
                lines.append(f"| {c['condition']} | {budget_kb(c['budget'])} | {c['a']['family']} {c['a']['op']} "
                             f"{c['a']['test_acc']:.3f} | {c['b']['family']} {c['b']['op']} {c['b']['test_acc']:.3f} | "
                             f"{c['diff']:+.3f} | [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['status']} | {self._reading(c)} |")
            lines.append("")
        lines += ["## P1 byte model (per training sample and epoch)", "",
                  "Uncompressed: measured within 5% of the formula. Compressed: the formula (before entropy coding) "
                  "is an upper bound.", "",
                  "| variant | measured | nominal | ratio | check |", "|---|---:|---:|---:|---|"]
        for row in s["byte_model"]:
            check = ("exact" if row["exact"] else "upper bound") + (" ok" if row.get("passed") else " FAILED")
            lines.append(f"| {row['variant']} | {row['measured']:.0f} | {row['nominal']:.0f} | {row['ratio']:.3f} | {check} |")
        return "\n".join(lines) + "\n"

    def run(self) -> dict:
        lrs = self.select_learning_rates()
        jobs = self.main_jobs(lrs)
        for job in jobs:
            self.runner.run(job)
        self.store.write_json("frontier_pilot/jobs.json", jobs)
        return self.analyze(jobs)


class _Analyzers(dict):
    """
    " Per-condition analyzers sharing the interval level of the current comparison family
    """
    ci = 0.95
