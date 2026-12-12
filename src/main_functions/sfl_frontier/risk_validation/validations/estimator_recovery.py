from __future__ import annotations

import numpy as np

from flex.ml_utils import console
from flex.ml_algorithms.decomposition import DecompositionArgs, DecompositionCalculator, MlpTermFitter, SyntheticDecompositionTask

from .run_store import RunStore


class EstimatorRecovery:
    """
    " Estimator recovery: do the estimators recover terms that are known exactly?

    For every synthetic scenario, training pool size and seed, four estimators (each an ensemble of
    ``synthetic.ensemble`` MLPs, calibrated when ``fitter.calibrate``) are fitted on the pool and
    evaluated on target samples, exactly as on real data. A weaker deployed model
    (``synthetic.deployed_fitter``) gives the capacity term, whose truth is the deployed model's Monte
    Carlo risk minus R_T(p_S). Terms in ``criterion_terms`` must be recovered, and so must the
    differences listed in ``differences`` (what the paper compares across representations).
    """

    TERMS = ("capacity", "mismatch", "conflict", "information", "irreducible")
    ESTIMATORS = (("group_x", "x", True, False), ("group_z", "z", True, False),
                  ("pooled_target", "z", False, True), ("pooled_erm", "z", False, None))

    def __init__(self, sections: dict, store: RunStore):
        self.args = DecompositionArgs(sections)
        self.rules = sections.get("validation", {}).get("estimator_recovery", {})
        self.store = store
        return

    def run(self) -> dict:
        synthetic = self.args.synthetic
        rows = []
        for scenario in synthetic["scenarios"]:
            config = {k: v for k, v in scenario.items() if k != "name"}
            task = SyntheticDecompositionTask(**config)
            truth = task.true_terms(int(synthetic.get("mc_samples", 200_000)))
            reference = task.sample(int(synthetic.get("mc_samples", 200_000)), seed=777, target=True)
            for n in synthetic["n_per_group"]:
                for seed in synthetic["seeds"]:
                    estimate, deployed_risk = self._estimate(task, int(n), int(seed),
                                                             int(synthetic.get("test_samples", 20_000)), reference)
                    exact = dict(truth["terms"], capacity=deployed_risk - truth["risks"]["pooled_erm"])
                    rows.append(dict(scenario=scenario["name"], n_per_group=int(n), seed=int(seed),
                                     truth=exact, mc_se=truth["se"], estimate=estimate))
                    console.out(f"[estimator_recovery] {scenario['name']} n={n} seed={seed}: "
                                + ", ".join(f"{t} {estimate[t]:.3f}/{exact[t]:.3f}" for t in self.TERMS))
        summary = self._summarize(rows)
        self.store.write_json("estimator_recovery/rows.json", rows)
        self.store.write_json("estimator_recovery/summary.json", summary)
        self.store.write_text("estimator_recovery/report.md", self._report(summary))
        return summary

    def _fit(self, config: dict, seed: int, train, field: str, grouped: bool, weights, task):
        return MlpTermFitter.from_config(config, seed=seed).fit(
            getattr(train, field), train.y, num_classes=task.classes, groups=train.k if grouped else None,
            num_groups=task.groups, weights=weights)

    def _estimate(self, task: SyntheticDecompositionTask, n: int, seed: int, test_samples: int, reference):
        synthetic = self.args.synthetic
        members = int(synthetic.get("ensemble", 1))
        seeds = [seed] if members == 1 else [100 * seed + m for m in range(members)]
        train = task.sample_per_group(n, seed=1000 + seed)
        test = task.sample(test_samples, seed=2000 + seed, target=True)
        nll = {}
        for key, field, grouped, pooled in self.ESTIMATORS:
            weights = None if pooled is None else task.target_prior_weights(train, pooled=pooled)
            runs = [self._fit(self.args.fitter, s, train, field, grouped, weights, task)
                    .nll(getattr(test, field), test.y, test.k if grouped else None) for s in seeds]
            nll[key] = DecompositionCalculator.ensemble(runs)
        deployed_config = {**self.args.fitter, "calibrate": False, **synthetic.get("deployed_fitter", {})}
        deployed = self._fit(deployed_config, seed, train, "z", False, None, task)
        nll["deployed"] = deployed.nll(test.z, test.y)[None]
        terms = DecompositionCalculator.compute(**nll)
        return {t: float(getattr(terms, t)) for t in self.TERMS}, float(deployed.nll(reference.z, reference.y).mean())

    def _tolerance(self, n: int, truth: float) -> float:
        small = n <= int(self.rules.get("small_n", 200))
        absolute = float(self.rules.get("small_n_abs_tol" if small else "abs_tol", 0.05 if small else 0.02))
        return max(absolute, float(self.rules.get("rel_tol", 0.10)) * abs(truth))

    def _summarize(self, rows: list[dict]) -> dict:
        counted = set(self.rules.get("criterion_terms", ["capacity", "mismatch", "conflict", "information"]))
        cells, means = {}, {}
        for row in rows:
            cells.setdefault((row["scenario"], row["n_per_group"]), []).append(row)
        out, passed = [], True
        for (scenario, n), group in sorted(cells.items()):
            entry = dict(scenario=scenario, n_per_group=n, terms={})
            for term in self.TERMS:
                truth = float(np.mean([r["truth"][term] for r in group]))
                estimates = np.array([r["estimate"][term] for r in group])
                error = float(abs(estimates.mean() - truth))
                tolerance = self._tolerance(n, truth)
                ok = error <= tolerance
                if term in counted:
                    passed &= ok
                means[(scenario, n, term)] = (float(estimates.mean()), truth)
                entry["terms"][term] = dict(truth=truth, mean=float(estimates.mean()),
                                            sd=float(estimates.std(ddof=1)) if len(estimates) > 1 else 0.0,
                                            error=error, tolerance=tolerance, passed=bool(ok), counted=term in counted)
            out.append(entry)
        differences = []
        for spec in self.rules.get("differences", []):
            for n in sorted({n for _, n in cells}):
                a, b = means.get((spec["a"], n, spec["term"])), means.get((spec["b"], n, spec["term"]))
                if a is None or b is None:
                    continue
                truth, estimate = a[1] - b[1], a[0] - b[0]
                tolerance = self._tolerance(n, truth)
                ok = abs(estimate - truth) <= tolerance
                passed &= ok
                differences.append(dict(a=spec["a"], b=spec["b"], term=spec["term"], n_per_group=n, truth=truth,
                                        estimate=estimate, error=abs(estimate - truth), tolerance=tolerance, passed=bool(ok)))
        return dict(passed=bool(passed), cells=out, differences=differences)

    def _report(self, summary: dict) -> str:
        lines = ["# Estimator recovery (synthetic data)", "", f"passed: **{summary['passed']}**", "",
                 "Terms marked counted enter the pass rule; the irreducible term is reported only "
                 "(its estimator bias cancels in every difference the paper uses).", "",
                 "| scenario | n/group | term | truth | estimate (mean ± sd) | error | tolerance | pass | counted |",
                 "|---|---:|---|---:|---:|---:|---:|---|---|"]
        for cell in summary["cells"]:
            for term, v in cell["terms"].items():
                lines.append(f"| {cell['scenario']} | {cell['n_per_group']} | {term} | {v['truth']:.3f} | "
                             f"{v['mean']:.3f} ± {v['sd']:.3f} | {v['error']:.3f} | {v['tolerance']:.3f} | "
                             f"{'yes' if v['passed'] else 'no'} | {'yes' if v['counted'] else 'no'} |")
        if summary["differences"]:
            lines += ["", "| difference | term | n/group | truth | estimate | error | tolerance | pass |",
                      "|---|---|---:|---:|---:|---:|---:|---|"]
            for d in summary["differences"]:
                lines.append(f"| {d['a']} - {d['b']} | {d['term']} | {d['n_per_group']} | {d['truth']:.3f} | "
                             f"{d['estimate']:.3f} | {d['error']:.3f} | {d['tolerance']:.3f} | "
                             f"{'yes' if d['passed'] else 'no'} |")
        return "\n".join(lines) + "\n"
