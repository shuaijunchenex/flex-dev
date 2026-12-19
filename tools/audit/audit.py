"""Validate individual runs before making any cross-run selections."""
from __future__ import annotations

from collections import defaultdict
import csv
from itertools import product

import yaml

from .analysis import analyze
from .analysis.crossover_analysis import observed_crossovers
from .metrics.accuracy import Evaluation
from .metrics.communication import Ledger
from .metrics.convergence import summarize
from .metrics.log_check import check_log
from .metrics.system_cost import measurements
from .readers import read_run
from .reporting import Reports
from .schema import Run, digest
from .theory import predict


def _selected(run, config):
    return (config["dataset"] in (None, run.dataset)
            and config["training_dtype"] in (None, run.training_dtype)
            and (not config["learning_rates"] or run.lr in config["learning_rates"])
            and (not run.cut or not config["cuts"] or run.cut in config["cuts"])
            and (run.method != "randtopk" or not config["ratios"] or run.ratio in config["ratios"])
            and (config["include_controls"] or not run.variant.startswith(("author_", "v2_", "shared_")))
            and all(not config[key] or value in config[key] for key, value in (
                ("seeds", run.seed), ("clients", run.clients), ("conditions", run.condition),
                ("methods", run.method))))


def _scenario(run: Run) -> dict:
    loader = run.info["data_loader"]
    # JPEG/WebP files have a byte representation in the FP16 comparison protocol.
    policy = "fp16" if run.method == "r" and run.wire_dtype == "uint8" else run.wire_dtype
    scenario = dict(dataset=run.dataset, clients=run.clients, condition=run.condition,
                    training_dtype=run.training_dtype, wire_policy=policy,
                    split_seed=loader.get("split_seed", 0), image_size=loader.get("size", 224),
                    resize=loader.get("resize", 256), split_policy=loader.get("split", "cell"),
                    limit=loader.get("limit"), num_classes=run.roles["server_yaml"]["nn_model"]["num_classes"])
    return dict(scene_id=digest(scenario)[:16], **scenario)


def _settings(run: Run):
    """Compare actual algorithm settings across seeds, ignoring machine paths and logger names."""
    settings = {}
    for role, cfg in run.roles.items():
        settings[role] = {}
        for name, section in cfg.items():
            if name in ("training_logger", "cache"):
                continue
            if isinstance(section, dict):
                skip = {"seed", "backbone_seed", "initialization_seed", "lora_seed", "device", "generator_seed",
                        "root", "cache_dir", "num_workers", "train_optimization"}
                section = {k: v for k, v in section.items() if k not in skip}
            settings[role][name] = section
    return digest(settings)


def _verify_prediction(ledger, prediction):
    """Check components as well as totals. Equal and opposite errors must not cancel."""
    if prediction is None:
        return ""
    fields = {"sync_up": prediction.sync_each_way, "sync_down": prediction.sync_each_way,
              "index_up": prediction.index_up, "label_up": prediction.label_up,
              "cut_grad_down": prediction.grad_down,
              "feature_up" if ledger.once else "activation_up": prediction.values_up}
    for epoch, events in ledger.events.items():
        for key, expected in fields.items():
            observed = sum(getattr(event, key) for event in events)
            if observed != expected:
                return f"epoch {epoch} {key}: observed {observed}, predicted {expected}"
    return ""


def _step_counts(record, roles):
    """Older JSONL files have no step counters. Leave those columns empty."""
    steps = record.get("optimizer_steps", {})
    if steps.keys() != roles:
        raise ValueError("Inconsistent optimizer counters across rounds")
    fields = {}
    for side, counts in steps.items():
        planned, completed = counts["planned"], counts["completed"]
        if type(planned) is not int or type(completed) is not int or not 0 <= completed <= planned:
            raise ValueError(f"Invalid {side} optimizer counts in round {record['round']}")
        fields[f"{side}_steps_planned"] = planned
        fields[f"{side}_steps_completed"] = completed
        fields[f"{side}_steps_skipped"] = planned - completed
        if "zero_update_clients" in counts:
            fields["zero_update_clients"] = counts["zero_update_clients"]
    return fields


def _measure(run: Run, reports: Reports):
    scenario = _scenario(run)
    base = dict(**scenario, run_id=run.run_id, method=run.method, op=run.op, seed=run.seed,
                family=run.family, progress_unit=run.progress_unit, n_train=run.n_train)
    evaluation, ledger = Evaluation(run), Ledger(run)
    timing = measurements(run)
    prediction = predict(run)
    mismatch = _verify_prediction(ledger, prediction)
    try:
        log = check_log(run)
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        log = "unreadable"
    if log not in ("verified", "absent"):
        reports.issue("csv_" + log, run.folder, "Use the verified JSONL predictions", run_id=run.run_id,
                      severity="warning")

    rounds, domains, details = [], [], []
    roles = run.records[0].get("optimizer_steps", {}).keys()
    totals = defaultdict(int)
    for record in run.records:
        steps = _step_counts(record, roles)
        for name, count in steps.items():
            totals[name] += count
        stats, events = ledger.advance(record["round"], prediction)
        point, groups = evaluation.point(record, stats["kib_per_sample"])
        run.points.append(point)
        rounds.append(dict(**base, **stats, **steps, epoch=point.epoch, val_accuracy=point.val_accuracy,
                           val_nll=point.val_nll, test_accuracy=point.test_accuracy, test_nll=point.test_nll,
                           worst_domain_accuracy=point.worst_domain_accuracy))
        domains.extend(dict(**base, **group) for group in groups)
        details.extend(dict(run_id=run.run_id, method=run.method, seed=run.seed, **event) for event in events)

    skipped = [f"{key}={value}" for key, value in totals.items() if key.endswith("_skipped") and value]
    if skipped:
        reports.issue("optimizer_steps_skipped", run.folder, ", ".join(skipped),
                      run_id=run.run_id, severity="warning")
    metadata = dict(**base, **totals, variant=run.variant, lr=run.lr, cut=run.cut, ratio=run.ratio,
                    wire_dtype=run.wire_dtype, epochs=len(run.records),
                    folder=str(run.folder), experiment=str(run.experiment), config_sha256=run.fingerprint,
                    evaluation_sha256=evaluation.signature, counts_sha256=digest(run.info["train_counts"]),
                    settings_sha256=_settings(run), csv_check=log, status="eligible",
                    theory_check="mismatch" if mismatch else ("matched" if prediction else "not_modeled"))
    if mismatch:
        metadata["status"] = "theory_mismatch"
        reports.issue("theory_mismatch", run.folder, mismatch, run_id=run.run_id)
    if not evaluation.domains.get("test"):
        reports.issue("unknown_domain", run.folder, "No reliable test domain mapping",
                      run_id=run.run_id, severity="warning")
    reports.tables["runs"].append(metadata)
    reports.tables["summary"].append(dict(**base, **summarize(run), **timing))
    reports.tables["rounds"].extend(rounds)
    reports.tables["domains"].extend(domains)
    reports.traffic.writerows(details)
    # Do not retain per-client traffic or JSONL lists for the entire experiment matrix.
    run.traffic.clear()
    run.records.clear()
    return scenario, metadata


class Audit:
    def __init__(self, config: dict, reports: Reports):
        self.config = config
        self.reports = reports
        self.scenes = {}
        self.groups = defaultdict(list)
        self.eligible = 0

    def ingest(self, folder, experiment=None):
        try:
            run = read_run(folder, experiment)
            if not _selected(run, self.config):
                self.reports.issue("filtered", folder, f"{run.method} outside requested selection", severity="info")
                return
            scene, meta = _measure(run, self.reports)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, yaml.YAMLError) as exc:
            self.reports.issue("invalid_run", folder, str(exc))
            return
        self.scenes[scene["scene_id"]] = scene
        self.groups[scene["scene_id"]].append((run, meta))

    def _reject(self, group, code, detail):
        for run, meta in group:
            meta["status"] = code
            self.reports.issue(code, run.folder, detail, run_id=run.run_id)

    def _comparable(self, group):
        signatures = {(m["evaluation_sha256"], m["counts_sha256"]) for _, m in group}
        if len(signatures) != 1:
            self._reject(group, "unpaired_samples", "Evaluation IDs, weights, splits or train counts disagree")
            return []

        by_op = defaultdict(list)
        for run, meta in group:
            by_op[run.op].append((run, meta))
        required = set(self.config["seeds"] or [run.seed for run, _ in group])
        ready = []
        for members in by_op.values():
            found = [r.seed for r, _ in members]
            if len(set(found)) != len(found):
                self._reject(members, "duplicate_seed", f"Multiple records per operating point and seed: {found}")
            elif required - set(found):
                self._reject(members, "missing_seed", f"Missing seeds: {sorted(required - set(found))}")
            elif len({m["settings_sha256"] for _, m in members}) > 1:
                self._reject(members, "inconsistent_settings", "Algorithm settings differ across seeds")
            elif any(m["status"] != "eligible" for _, m in members):
                for _, meta in members:
                    if meta["status"] == "eligible":
                        meta["status"] = "excluded_pair"
            else:
                ready.extend(run for run, _ in members)
        return ready

    def finish(self):
        seen = set()
        for scene_id, group in sorted(self.groups.items()):
            scene = self.scenes[scene_id]
            seen.add((scene["clients"], scene["condition"]))
            runs = self._comparable(group)
            missing = sorted(set(self.config["methods"]) - {r.method for r in runs})
            if missing:
                self.reports.issue("missing_methods", scene_id, ", ".join(missing))
            if not runs:
                continue
            self.eligible += len(runs)
            missing_ratios = set()
            if "randtopk" in self.config["methods"]:
                missing_ratios = set(self.config["ratios"]) - {r.ratio for r in runs if r.method == "randtopk"}
                if missing_ratios and "randtopk" not in missing:
                    self.reports.issue("missing_ratios", scene_id, str(sorted(missing_ratios)))
            prefix = dict(**scene, methods_present=",".join(sorted({r.method for r in runs})),
                          seeds=",".join(str(n) for n in sorted({r.seed for r in runs})),
                          coverage="partial" if missing or missing_ratios else "available")
            results = analyze(runs, self.config)
            for name, rows in zip(("budgets", "targets", "comparisons"), results):
                self.reports.tables[name].extend(dict(**prefix, **row) for row in rows)
            self.reports.tables["target_comparisons"].extend(
                dict(**prefix, **row) for row in observed_crossovers(results[1]))
        for clients, condition in product(self.config["clients"], self.config["conditions"]):
            if (clients, condition) not in seen:
                self.reports.issue("missing_scenario", self.config["dataset"] or "*",
                                   f"K={clients}, condition={condition}")
        if not self.groups:
            self.reports.issue("no_data", "", "No usable runs matched the analysis settings")
        self.reports.finish_runs()
