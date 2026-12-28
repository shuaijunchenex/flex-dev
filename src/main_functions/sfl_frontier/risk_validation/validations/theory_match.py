from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

from flex.ml_utils import console

from .job_runner import JobRunner
from .real_decomposer import RealDecomposer
from .run_store import RunStore


class TheoryMatch:
    """
    " Theory match: does the decomposition explain the frontier pilot?

    For representative operating points of F and R in every condition, the deployed model (the
    pilot's own runs, same names) and ensembled, calibrated estimators with independent seeds give
    all four terms (``RealDecomposer.condition``). The capacity term (1) is what one deployed model
    loses against the estimators' ensemble. Conditions in ``frozen_features_only_conditions`` decompose frozen features only;
    they extend the severity ladder of the monotonicity check. Checks:

    - P3: the information term of F grows with the corruption severity (Spearman);
    - P4: on clean data the information term of F stays small;
    - attribution: where F and R differ in test CE, the difference of their information terms
      explains most of it (diagnostic);
    - selection rule: the representation with the smaller capacity + information is the one with the
      lower deployed CE.

    T is not decomposed here: its estimators would retrain the front and measure the best reachable
    representation, not the deployed one; that needs estimators on the trained front's frozen features.
    """

    def __init__(self, sections: dict, store: RunStore, runner: JobRunner):
        self.cfg = sections.get("validation", {}).get("theory_match", {})
        self.pilot = sections.get("validation", {}).get("frontier_pilot", {})
        self.lr = sections.get("validation", {}).get("lr", {})
        decomposition = sections.get("decomposition", {})
        self.decomposer = RealDecomposer(runner, bootstrap=int(decomposition.get("bootstrap", 1000)),
                                         ci=float(decomposition.get("ci", 0.95)),
                                         estimators=sections.get("validation", {}).get("estimators"))
        self.store, self.runner = store, runner
        self.dataset = self.cfg["dataset"]
        self.target = self.pilot.get("target", "source")
        return

    def _learning_rates(self) -> dict:
        path = self.store.root / "frontier_pilot" / "learning_rates.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def _lr(self, lrs: dict, family: str, op: str) -> float:
        key = {"frozen_features": f"frozen_features:{op.split('-')[0]}", "raw_images": "raw_images",
               "trainable_front": f"trainable_front:{op}", "reference_images": "raw_images"}[family]
        if key in lrs:
            return float(lrs[key])
        value = self.lr.get(family if family != "reference_images" else "raw_images", 3e-4)
        if isinstance(value, dict):
            return float(value.get(op.split("-")[0], value.get("default", 1e-3)))
        return float(value)

    def _deployed(self, lrs: dict, condition: str):
        def losses(family: str, op: str) -> dict:
            jobs = [RealDecomposer.job(self.dataset, family, op, condition, s, self._lr(lrs, family, op), "deployed",
                                       self.target, prefix="frontier_pilot/") for s in self.cfg["seeds"]]
            return self.decomposer.losses(jobs)
        return losses

    def run(self) -> dict:
        lrs = self._learning_rates()
        f_only = set(self.cfg.get("frozen_features_only_conditions", []))
        conditions = []
        for condition in self.cfg["conditions"]:
            reps = [r for r in self.cfg["representatives"] if condition not in f_only or r.startswith("frozen_features:")]
            result = self.decomposer.condition(self.dataset, condition, reps, lambda f, o: self._lr(lrs, f, o),
                                               self.target, deployed=self._deployed(lrs, condition))
            conditions.append(result)
            for row in result["rows"]:
                t = row["terms"]
                capacity = "n/a" if t["capacity"] is None else f"{t['capacity']:.3f}"
                console.out(f"[theory_match] {condition} {row['family']}:{row['op']} capacity {capacity} "
                            f"information {t['information']:.3f}")
        summary = self._checks(conditions)
        self.store.write_json("theory_match/summary.json", summary)
        self.store.write_text("theory_match/report.md", self._report(summary))
        return summary

    def _checks(self, conditions: list[dict]) -> dict:
        rows = [row for result in conditions for row in result["rows"]]

        def find(condition, family, op):
            return next((r for r in rows if r["condition"] == condition and r["family"] == family and r["op"] == op), None)

        f_reps = [r.split(":", 1)[1] for r in self.cfg["representatives"] if r.startswith("frozen_features:")]
        r_reps = [r.split(":", 1)[1] for r in self.cfg["representatives"] if r.startswith("raw_images:")]
        monotone = [c for c in self.cfg.get("monotone", []) if c in self.cfg["conditions"]]
        p3 = {}
        for op in f_reps:
            values = [find(c, "frozen_features", op)["terms"]["information"] for c in monotone]
            p3[op] = dict(conditions=monotone, values=values,
                          spearman=float(spearmanr(range(len(values)), values)[0]) if len(values) > 2 else None)
        # P3 is judged on the deepest cut: a shallow cut legitimately loses nothing until strong corruption
        deepest = max(f_reps, key=lambda op: int(op.split("-")[0][1:])) if f_reps else None
        judged = [op for op in self.cfg.get("p3_ops") or [deepest] if op in p3]
        # A check is None (not tested) when the study lacks its conditions, e.g. no severity ladder
        p3_pass = None if len(monotone) < 3 or not judged else all(
            p3[op]["spearman"] is not None and p3[op]["spearman"] >= float(self.cfg.get("p3_min_spearman", 0.8))
            for op in judged)
        for op in p3:
            p3[op]["judged"] = op in judged
        p4 = {op: find("clean", "frozen_features", op)["terms"]["information"] for op in f_reps} if "clean" in self.cfg["conditions"] else {}
        p4_pass = None if not p4 else all(v <= float(self.cfg.get("p4_max_information", 0.05)) for v in p4.values())

        pairs, rule = [], []
        min_gap = float(self.cfg.get("attribution_min_gap", 0.05))
        for condition in self.cfg["conditions"]:
            for fo in f_reps:
                for ro in r_reps:
                    f, r = find(condition, "frozen_features", fo), find(condition, "raw_images", ro)
                    if f is None or r is None:
                        continue
                    gap = f["deployed_ce"] - r["deployed_ce"]
                    if abs(gap) < min_gap:
                        continue
                    if condition in self.pilot.get("strong", []):
                        share = (f["terms"]["information"] - r["terms"]["information"]) / gap
                        pairs.append(dict(condition=condition, frozen_features=fo, raw_images=ro, ce_gap=gap, information_share=share))
                    if f["terms"]["capacity"] is None or r["terms"]["capacity"] is None:
                        continue
                    score = {k: x["terms"]["capacity"] + x["terms"]["information"] for k, x in (("frozen_features", f), ("raw_images", r))}
                    predicted = min(score, key=score.get)
                    actual = "frozen_features" if gap < 0 else "raw_images"
                    rule.append(dict(condition=condition, frozen_features=fo, raw_images=ro, ce_gap=gap, predicted=predicted, actual=actual,
                                     consistent=predicted == actual))
        min_share = float(self.cfg.get("attribution_min_share", 0.7))
        attribution_pass = bool(pairs) and bool(np.mean([p["information_share"] >= min_share for p in pairs])
                                                >= float(self.cfg.get("attribution_min_fraction", 0.8)))
        rule_min = float(self.cfg.get("rule_min_fraction", 0.8))
        rule_pass = None if not rule else bool(np.mean([p["consistent"] for p in rule]) >= rule_min)
        unidentifiable = [f"{r['condition']} {r['family']}:{r['op']}" for r in rows if r["terms"]["capacity"] is None]
        tested = [c for c in (p3_pass, p4_pass, rule_pass) if c is not None]
        return dict(passed=bool(tested) and all(tested), p3=dict(passed=p3_pass, by_op=p3),
                    p4=dict(passed=p4_pass, information=p4), selection_rule=dict(passed=rule_pass, pairs=rule),
                    attribution=dict(passed=attribution_pass, pairs=pairs), capacity_unidentifiable=unidentifiable,
                    rows=rows, conditions=[{k: v for k, v in c.items() if k != "rows"} for c in conditions])

    def _report(self, s: dict) -> str:
        def state(value):
            return "not tested" if value is None else value

        lines = ["# Theory match: decomposition vs frontier pilot", "",
                 f"passed: **{s['passed']}** (P3 {state(s['p3']['passed'])}, P4 {state(s['p4']['passed'])}, selection rule "
                 f"{state(s['selection_rule']['passed'])}; attribution {s['attribution']['passed']} is diagnostic)", "",
                 "Estimators: ensembles of independent seeds, temperature-calibrated; raw images and the reference "
                 "with augmentation like their deployed models, frozen features without. "
                 "(1) capacity = deployed CE - ensemble CE; n/a = not identifiable.", "",
                 "| condition | representation | deployed CE | (1) capacity | (2) mismatch | (3) conflict | (4) information |",
                 "|---|---|---:|---:|---:|---:|---:|"]
        for r in s["rows"]:
            t = r["terms"]
            capacity = "n/a" if t["capacity"] is None else f"{t['capacity']:.3f}"
            lines.append(f"| {r['condition']} | {r['family']}:{r['op']} | {r['deployed_ce']:.3f} | {capacity} | "
                         f"{t['mismatch']:.3f} | {t['conflict']:.3f} | {t['information']:.3f} |")
        lines += ["", "| condition | reference (lowest validation CE) | augmentation gain of group estimators |", "|---|---|---|"]
        for c in s["conditions"]:
            gains = ", ".join(f"{g['family']}:{g['op']} {g['augmentation_gain']:+.3f}" for g in c["augmentation"])
            lines.append(f"| {c['condition']} | {c['reference']} | {gains} |")
        lines += ["", "| frozen_features op | conditions | information | Spearman | judged |", "|---|---|---|---:|---|"]
        for op, v in s["p3"]["by_op"].items():
            rho = "n/a" if v["spearman"] is None else f"{v['spearman']:.2f}"
            lines.append(f"| {op} | {', '.join(v['conditions'])} | {', '.join(f'{x:.3f}' for x in v['values'])} | {rho} | "
                         f"{'yes' if v.get('judged') else 'no'} |")
        lines += ["", "| condition | frozen_features | raw_images | CE gap (frozen_features - raw_images) | lower capacity + information | lower deployed CE | consistent |",
                  "|---|---|---|---:|---|---|---|"]
        for p in s["selection_rule"]["pairs"]:
            lines.append(f"| {p['condition']} | {p['frozen_features']} | {p['raw_images']} | {p['ce_gap']:+.3f} | {p['predicted']} | "
                         f"{p['actual']} | {p['consistent']} |")
        lines += ["", "| condition | frozen_features | raw_images | CE gap (frozen_features - raw_images) | share explained by (4) |", "|---|---|---|---:|---:|"]
        for p in s["attribution"]["pairs"]:
            lines.append(f"| {p['condition']} | {p['frozen_features']} | {p['raw_images']} | {p['ce_gap']:+.3f} | {p['information_share']:.2f} |")
        if s["capacity_unidentifiable"]:
            lines += ["", "Capacity not identifiable (deployed losses equal the estimator's): "
                      + ", ".join(s["capacity_unidentifiable"])]
        return "\n".join(lines) + "\n"
