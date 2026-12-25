from __future__ import annotations

import math

import numpy as np
from torch import nn

from flex.ml_utils import console
from flex.ml_utils.analysis import DeviceCost, FrontierAnalyzer
from flex.ml_models.split.split_mobilenetv2 import NNModel_SplitMobileNetV2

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
    Families: frozen_features, raw_images, trainable_front (``trainable_front_variants``), split_lora
    (``split_lora_variants``: LoRA factors on a frozen front and rear, only the front factors exchanged) and
    local_loss (``local_loss_variants``: the front trains on an auxiliary head's local loss, no gradient comes
    back). With ``federated_ops`` the federated-learning baseline (run on its own by ``src/test/sfl/fl_baseline``
    and read from ``federated_results``) joins both frontiers and KC4 (federated vs trainable_front) and KC5
    (federated vs frozen_features under strong corruption) are added; with split_lora as well KC6 (split_lora vs
    federated, both train the same LoRA factors). Every frontier point carries its device compute (GMACs per
    training sample).
    """

    FAMILIES = ("frozen_features", "raw_images", "trainable_front")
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

    # Families that train a front on the device and send cut activations, and the menu key of each
    SPLIT_FAMILIES = {"trainable_front": "trainable_front_variants", "split_lora": "split_lora_variants",
                      "local_loss": "local_loss_variants"}

    def _variants(self, family: str = "trainable_front") -> dict:
        """
        " The menu of a front-training family, a list (so a smoke override replaces it): ``{name, method, ...,
        " cut}`` per variant; ``cut`` (optional) is the variant's cut entry, otherwise the study's
        " ``nn_model.trainable_front_cut_entry``; a split_lora variant also has ``rank`` (optionally ``rear``,
        " ``alpha``), a local_loss variant optionally ``aux_hidden``
        """
        return {v["name"]: {k: x for k, x in v.items() if k != "name"}
                for v in self.cfg.get(self.SPLIT_FAMILIES[family]) or []}

    def _split_families(self) -> list[str]:
        return [family for family in self.SPLIT_FAMILIES if self._variants(family)]

    def _cut_of(self, variant: str, family: str = "trainable_front") -> str:
        default = self.sections.get("nn_model", {}).get("trainable_front_cut_entry", "E3")
        return self._variants(family).get(variant, {}).get("cut", default)

    def select_learning_rates(self) -> dict:
        grid, seed, chosen = self.cfg["lr_grid"], int(self.cfg.get("lr_seed", 1)), {}

        def best(jobs):
            scores = []
            for job in jobs:
                record = self.runner.run(job)
                scores.append((JobRunner.best_checkpoint(record, "val_acc")["val_acc"], -job["lr"], job["lr"]))
            return max(scores)[2]

        entries = sorted({op.split("-")[0] for op in self.cfg["frozen_features_ops"]})
        for entry in entries:
            values = grid.get(f"frozen_features_{entry}", grid["frozen_features"])
            chosen[f"frozen_features:{entry}"] = best([self._job("frozen_features", f"{entry}-b8", "clean", seed, lr,
                                                                 tag="lr-frozen_features") for lr in values])
        chosen["raw_images"] = best([self._job("raw_images", self.cfg["raw_images_lr_op"], "clean", seed, lr,
                                               tag="lr-raw_images") for lr in grid["raw_images"]])
        for family in self._split_families():
            for name, variant in self._variants(family).items():
                chosen[f"{family}:{name}"] = best([self._job(family, name, "clean", seed, lr, compression=variant,
                                                             tag=f"lr-{family}") for lr in grid[family]])
        self.store.write_json("frontier_pilot/learning_rates.json", chosen)
        return chosen

    def seeds_of(self, condition: str) -> list[int]:
        """
        " ``condition_seeds`` gives some conditions more seeds; the analysis keeps the seeds every operating
        " point of a condition has, so the whole menu of that condition gets them
        """
        return list((self.cfg.get("condition_seeds") or {}).get(condition, self.cfg["seeds"]))

    def main_jobs(self, lrs: dict) -> list[dict]:
        jobs = []
        noaug = {"augment": False}
        for condition in self.cfg["conditions"]:
            for seed in self.seeds_of(condition):
                for op in self.cfg["frozen_features_ops"]:
                    jobs.append(self._job("frozen_features", op, condition, seed,
                                          lrs[f"frozen_features:{op.split('-')[0]}"]))
                for op in self.cfg["raw_images_ops"]:
                    jobs.append(self._job("raw_images", op, condition, seed, lrs["raw_images"]))
                for op in self.cfg.get("raw_images_unaugmented_ops", []):
                    jobs.append(self._job("raw_images", op, condition, seed, lrs["raw_images"], trainer=noaug,
                                          tag="raw_images-unaugmented"))
                for family in self._split_families():
                    for name, variant in self._variants(family).items():
                        jobs.append(self._job(family, name, condition, seed, lrs[f"{family}:{name}"],
                                              compression=variant))
                if self.cfg.get("trainable_front_unaugmented", True):
                    jobs.append(self._job("trainable_front", "none", condition, seed, lrs["trainable_front:none"],
                                          trainer=noaug, compression=self._variants()["none"],
                                          tag="trainable_front-unaugmented"))
        return jobs

    ########################################
    # Analysis

    @property
    def federated(self):
        """
        " The federated-learning baseline's results (``federated_results``, ``federated_learning_rates``), when
        " ``federated_ops`` is set
        """
        if "_federated" not in self.__dict__:
            from .federated_results import FederatedResults

            self._federated = FederatedResults(self.cfg["federated_results"], self.cfg["federated_learning_rates"],
                                               self.cfg.get("federated_study", self.dataset), self.builder.split) \
                if self.cfg.get("federated_ops") else None
        return self._federated

    def _federated_runs(self, condition: str) -> list[dict]:
        if self.federated is None:
            return []
        data = self.builder.bundle(condition)
        out = []
        for op in self.cfg["federated_ops"]:
            for seed in self.seeds_of(condition):
                record = self.federated.record(op, condition, seed, data)
                out.append(dict(family="federated", op=op, seed=seed, checkpoints=record["checkpoints"],
                                clusters=record["test_clusters"], ids=record["test_ids"]))
        return out

    def _runs(self, jobs: list[dict], condition: str) -> list[dict]:
        out = []
        for job in jobs:
            if job["condition"] != condition:
                continue
            record = self.runner.run(job)
            family = job["name"].split("/")[3]  # the family, or e.g. raw_images-unaugmented
            out.append(dict(family=family, op=job["op"], seed=job["seed"], checkpoints=record["checkpoints"],
                            clusters=record["test_clusters"], ids=record["test_ids"]))
        return out + self._federated_runs(condition)

    def _train_per_client(self) -> float:
        """
        " Mean training samples per client: run bytes are per-client means, so per-sample budgets and the byte
        " model divide by the mean (with one client, its training set)
        """
        bundle = self.builder.bundle("clean")
        return float(np.mean([len(bundle.indices("train", c)) for c in sorted(set(self.builder.clients))]))

    def _budgets(self) -> list[float]:
        n_train = self._train_per_client()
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
        federated = bool(self.cfg.get("federated_ops"))
        split = [family for family in self._split_families() if family != "trainable_front"]
        added = tuple(split) + (("federated",) if federated else ())
        families = ("frozen_features", "raw_images", "trainable_front", "raw_images-unaugmented",
                    "trainable_front-unaugmented") + added
        # Every family but raw images keeps the raw data on the device, so they join the privacy frontier too
        unconstrained, privacy = self.FAMILIES + added, ("frozen_features", "trainable_front") + added
        for condition in self.cfg["conditions"]:
            runs = self._runs(jobs, condition)
            analyzers[condition] = FrontierAnalyzer(runs, clusters=runs[0]["clusters"],
                                                    bootstrap=int(self.cfg.get("bootstrap", 1000)))
            frontiers[condition] = {fam: analyzers[condition].frontier(fam, budgets) for fam in families}
            frontiers[condition]["unconstrained"] = analyzers[condition].frontier(unconstrained, budgets)
            frontiers[condition]["privacy"] = analyzers[condition].frontier(privacy, budgets)
            for rows in frontiers[condition].values():
                for row in rows:
                    if row.get("family"):
                        row["device_gmacs"] = self._device_gmacs(row["family"], row["op"], row["epoch"])

        def feasible(condition, budget, *families):
            return all(analyzers[condition].select(f, budget) is not None for f in families)

        kc1_max = float(self.cfg.get("kc1_max_kb_per_sample", 1.0))
        # A run over a subset of conditions (sharded across processes) may not include clean.
        kc1_cells = [("clean", b) for b, kb in zip(budgets, self.cfg["budgets_kb_per_sample"])
                     if kb <= kc1_max and feasible("clean", b, "frozen_features", "raw_images")] if "clean" in analyzers else []
        kc2_cells = [(c, b) for c in self.cfg["strong"] if c in analyzers for b in budgets
                     if feasible(c, b, "trainable_front", "frozen_features")]
        kc3_cells = kc2_cells
        threshold = float(self.cfg.get("threshold", 0.02))
        kc1 = self._classify_cells(analyzers, kc1_cells, "frozen_features", "raw_images", threshold)
        kc2 = self._classify_cells(analyzers, kc2_cells, "trainable_front", ("frozen_features", "raw_images"), threshold)
        kc3 = self._classify_cells(analyzers, kc3_cells, "trainable_front", "frozen_features",
                                   float(self.cfg.get("h4_threshold", 0.05)))
        extra = {}
        if federated:
            kc4_cells = [(c, b) for c in self.cfg["conditions"] if c in analyzers for b in budgets
                         if feasible(c, b, "federated", "trainable_front")]
            kc5_cells = [(c, b) for c in self.cfg["strong"] if c in analyzers for b in budgets
                         if feasible(c, b, "federated", "frozen_features")]
            extra = dict(kc4=self._classify_cells(analyzers, kc4_cells, "federated", "trainable_front", threshold),
                         kc5=self._classify_cells(analyzers, kc5_cells, "federated", "frozen_features",
                                                  float(self.cfg.get("h4_threshold", 0.05))))
        if federated and "split_lora" in split:
            # Same LoRA factors trained either split (activations every step) or federated (factors every round)
            kc6_cells = [(c, b) for c in self.cfg["conditions"] if c in analyzers for b in budgets
                         if feasible(c, b, "split_lora", "federated")]
            extra["kc6"] = self._classify_cells(analyzers, kc6_cells, "split_lora", "federated", threshold)

        h3 = self._status([c["status"] for c in kc2], fail_if_any="superior", hold_if_all="noninferior")
        h4 = self._status([c["status"] for c in kc3], hold_if_any="superior", fail_if_all="noninferior")
        outcome = self._outcome(h3, h4)
        winners = {name: sorted({row["family"] for c in self.cfg["conditions"] for row in frontiers[c][name] if row.get("family")})
                   for name in ("unconstrained", "privacy")}
        no_go = all(len(v) <= 1 for v in winners.values())
        summary = dict(budgets=budgets, budgets_kb_per_sample=self.cfg["budgets_kb_per_sample"], kc1=kc1, kc2=kc2,
                       kc3=kc3, **extra, h3=h3, h4=h4, outcome="No-go" if no_go else outcome,
                       frontier_winners=winners, seeds={c: analyzers[c].seeds for c in self.cfg["conditions"]},
                       byte_model=self._byte_model(jobs), frontiers=frontiers)
        self.store.write_json("frontier_pilot/summary.json", summary)
        self.store.write_text("frontier_pilot/report.md", self._report(summary))
        return summary

    def _forward_macs(self, entry: str) -> int:
        """
        " Forward MACs of the MobileNetV2 layers up to ``entry`` (``E5`` includes pooling, i.e. the whole backbone)
        """
        cache = self.__dict__.setdefault("_macs", {})
        if entry not in cache:
            layers = NNModel_SplitMobileNetV2.backbone_layers(pretrained=False)
            cache[entry] = DeviceCost.forward_macs(nn.Sequential(*layers[: NNModel_SplitMobileNetV2.ENTRIES[entry] + 1]),
                                                   int(self.builder.cfg.get("size", 224)))
        return cache[entry]

    def _device_gmacs(self, family: str, op: str, epoch: int) -> float:
        """
        " Device GMACs per training sample of a frontier point (the head is ignored: under 0.1% of the backbone)
        """
        base = family.split("-")[0]
        if base == "frozen_features":
            parsed = JobRunner.parse_feature_op(op)
            macs = DeviceCost.per_sample("frozen_once", epoch, front_macs=self._forward_macs(parsed["entry"]),
                                         views=parsed["views"] or 1)
        elif base == "raw_images":
            macs = DeviceCost.per_sample("raw_once", epoch)
        elif base in self.SPLIT_FAMILIES:
            macs = DeviceCost.per_sample("trainable_per_round", epoch, lora=base == "split_lora",
                                         front_macs=self._forward_macs(self._cut_of(op, base)))
        else:
            macs = DeviceCost.per_sample("model_per_round", epoch, full_macs=self._forward_macs("E5"),
                                         lora=JobRunner.parse_federated_op(op)["rank"] > 0)
        return macs / 1e9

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
        " P1: measured per-sample per-epoch activation + gradient bytes of each front-training variant against the nominal
        " formula (before entropy coding). The second epoch is used when there is one: the first holds the
        " channel method's initial full-activation calibration.
        """
        n_train = self._train_per_client()
        kinds = ("sample", "grad", "calib")
        rows = []
        for family, name, c in ((f, n, c) for f in self._split_families() for n, c in self._variants(f).items()):
            shape = NNModel_SplitMobileNetV2.cut_shape(self._cut_of(name, family), int(self.builder.cfg.get("size", 224)))
            d, channels = math.prod(shape), shape[0]
            job = next((j for j in jobs if j["op"] == name and j["condition"] == "clean"
                        and j["name"].split("/")[3] == family), None)
            if job is None:
                continue
            checkpoints = self.runner.run(job)["checkpoints"]
            totals = [sum(cp["bytes_by_kind"].get(k, 0) for k in kinds) for cp in checkpoints[:2]]
            measured = (totals[1] - totals[0] if len(totals) > 1 else totals[0]) / n_train
            method = c.get("method", "none")
            directions = 1 if family == "local_loss" else 2         # local loss: activations up, no gradient down
            if method == "none":
                nominal = directions * d * (2 if c.get("value_dtype", "bf16") == "bf16" else 4)
            elif method == "quant":
                nominal = directions * math.ceil(d * c.get("bits", 8) / 8)
            elif method == "rand_topk":
                k = math.ceil(c["ratio"] * d)
                vb = c.get("value_bits", 8)
                nominal = directions * math.ceil(k * vb / 8) + min(math.ceil(d / 8),
                                                                   math.ceil(k * math.ceil(math.log2(d)) / 8))
            else:
                kept = math.ceil(c["ratio"] * channels) / channels
                nominal = directions * math.ceil(kept * d * c.get("value_bits", 8) / 8)
            rows.append(dict(variant=f"{family}:{name}", measured=measured, nominal=nominal,
                             ratio=measured / nominal, exact=method == "none",
                             # Entropy coding makes the nominal formula an upper bound for compressed variants
                             passed=abs(measured / nominal - 1) <= self.P1_TOLERANCE if method == "none"
                             else measured <= nominal * (1 + self.P1_TOLERANCE)))
            if family in ("split_lora", "local_loss") and len(set(self.builder.clients)) > 1:
                rows.append(self._front_sync_row(job, checkpoints, n_train))
        rows += self._federated_byte_model(n_train)
        return rows

    def _front_sync_row(self, job: dict, checkpoints: list[dict], n_train: float) -> dict:
        """
        " Client-side synchronization of a multi-client run: from round 2 on every client downloads and uploads
        " once per round only the front's LoRA factors (split_lora), or its front and auxiliary head (local_loss)
        """
        from flex.ml_models.split.auxiliary_head import AuxiliaryHead
        from flex.ml_models.nn_model_factory import NNModelFactory
        from flex.ml_utils.model_utils import ModelUtils

        resolved = self.runner.resolve(job)
        model = NNModelFactory.create(NNModelFactory.create_args(dict(resolved["nn_model"], pretrained=False)))
        model.set_front_trainable()
        state = model.front.state_dict()
        values = sum(state[k].numel() for k in ModelUtils.synchronized_state_keys(model.front))
        if job["family"] == "local_loss":
            channels = NNModel_SplitMobileNetV2.cut_shape(model.cut_entry, int(self.builder.cfg.get("size", 224)))[0]
            values += AuxiliaryHead.values(channels, self.builder.num_classes,
                                           int(resolved["sfl_trainer"].get("aux_hidden", 0)))
        nominal = 2 * values * int(resolved["sfl_trainer"].get("sync_bytes_per_value", 2)) / n_train
        sync = [cp["bytes_by_kind"].get("sync", 0) for cp in checkpoints[:2]]
        measured = (sync[1] - sync[0]) / n_train if len(sync) > 1 else float("nan")
        return dict(variant=f"{job['family']}:{job['op']} front sync", measured=measured, nominal=nominal,
                    ratio=measured / nominal, exact=True, passed=abs(measured / nominal - 1) <= self.P1_TOLERANCE)

    def _federated_byte_model(self, n_train: float) -> list[dict]:
        """
        " Every federated round: each client downloads and uploads its synchronized state once (checked on round 2
        " of a clean run against the model and the bytes per value of that run's experiment yaml)
        """
        from flex.fed_strategy.runner_strategy_impl._fedavg_metered_runner_strategy import FedAvgMeteredRunnerStrategy
        from flex.ml_models.nn_model_factory import NNModelFactory
        from flex.ml_utils.communication import TensorWire, state_bytes

        rows = []
        if self.federated is None or "clean" not in self.cfg["conditions"]:
            return rows
        seed = self.seeds_of("clean")[0]
        for op in self.cfg["federated_ops"]:
            checkpoints = self.federated.record(op, "clean", seed, self.builder.bundle("clean"))["checkpoints"]
            if len(checkpoints) < 2:
                continue
            measured = (checkpoints[1]["bytes_by_kind"]["sync"] - checkpoints[0]["bytes_by_kind"]["sync"]) / n_train
            sections = self.federated.experiment_sections(op, "clean", seed)
            model = NNModelFactory.create(NNModelFactory.create_args(dict(sections["model"]["nn_model"],
                                                                          pretrained=False)))
            runner = sections["runner_strategy"]["strategy"]
            wire = TensorWire(runner.get("wire_dtype"))
            keys = FedAvgMeteredRunnerStrategy.synchronized_keys(
                model, runner.get("fixed_keys") or (), include_dense_buffers=wire.dtype is not None)
            if wire.dtype is not None:
                size = wire.state_bytes(model.state_dict(), keys)
            else:
                size = state_bytes(model.state_dict(), keys, bytes_per_value=runner.get("bytes_per_value", 2))
            nominal = 2 * size / n_train
            rows.append(dict(variant=f"federated:{op}", measured=measured, nominal=nominal, ratio=measured / nominal, exact=True,
                             passed=abs(measured / nominal - 1) <= self.P1_TOLERANCE))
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
                 "seeds: " + "; ".join(f"{c} {len(v)}" for c, v in s.get("seeds", {}).items()), "",
                 "Status: superior = A better by the threshold; noninferior = B not worse than A by more than delta; "
                 "the reading column states it in words.", ""]
        sections = [("KC1 clean: frozen_features vs raw_images (A = frozen_features)", "kc1"),
                    ("KC2 strong: trainable_front vs best of frozen_features, raw_images (A = trainable_front)", "kc2"),
                    ("KC3 strong, privacy: trainable_front vs frozen_features (A = trainable_front)", "kc3")]
        if "kc4" in s:
            sections += [("KC4 every condition: federated vs trainable_front, both adapt the model on the device "
                          "(A = federated)", "kc4"),
                         ("KC5 strong, privacy: federated vs frozen_features (A = federated)", "kc5")]
        if "kc6" in s:
            sections += [("KC6 every condition: split_lora vs federated, the same LoRA factors trained split or "
                          "federated (A = split_lora)", "kc6")]
        for title, key in sections:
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
        lines += ["", "## Device compute of the frontier points", "",
                  f"GMACs per training sample on the device ({DeviceCost.TRAIN_FACTOR}x forward per trained epoch, "
                  f"{DeviceCost.LORA_TRAIN_FACTOR}x with a frozen LoRA backbone; raw images 0).", "",
                  "| condition | KB/sample | unconstrained (op, acc, GMACs) | privacy (op, acc, GMACs) |",
                  "|---|---:|---|---|"]
        shown = [k for k in self.cfg.get("report_budgets_kb", [1, 16, 256, 4096]) if k in kb]
        for condition, frontier in s["frontiers"].items():
            for k in shown:
                cells = []
                for name in ("unconstrained", "privacy"):
                    row = frontier[name][kb.index(k)]
                    cells.append(f"{row['family']} {row['op']} {row['test_acc']:.3f} {row['device_gmacs']:.2f}"
                                 if row.get("family") else "-")
                lines.append(f"| {condition} | {k} | {cells[0]} | {cells[1]} |")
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
