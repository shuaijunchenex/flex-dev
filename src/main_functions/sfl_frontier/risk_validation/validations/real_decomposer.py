from __future__ import annotations

import numpy as np

from flex.sfl.decomposition import DecompositionCalculator

from .job_runner import JobRunner


class RealDecomposer:
    """
    " The four-term decomposition on real data, from runs of the SFL trainers.

    Every estimator (the reference and the three estimators of a representation) is an ensemble of
    runs with their own seeds, disjoint from the deployed model's: the ensemble's per-sample log
    loss is that of the averaged predicted probability of the true class. Estimators use the
    estimator trainer settings (``estimators.trainer``: by default temperature calibration and no
    augmentation) and the calibrated checkpoint with the lowest validation CE. The deployed model
    keeps its own seeds, its uncalibrated outputs and its best-validation-CE checkpoint.
    """

    ROLES = ("group", "pooled_target", "pooled_erm")

    def __init__(self, runner: JobRunner, *, bootstrap: int = 1000, ci: float = 0.95, estimators: dict | None = None):
        self.runner, self.bootstrap, self.ci = runner, bootstrap, ci
        cfg = estimators or {}
        self.seeds = [int(s) for s in cfg.get("seeds", [101, 102, 103])]
        self.trainer = dict(cfg.get("trainer", {"calibrate": True, "augment": False}))
        self.converged_fraction = float(cfg.get("converged_fraction", 0.8))
        self.views = int(cfg.get("augmented_views", 4))
        return

    def condition(self, dataset: str, condition: str, representations: list[str], lr_for, target: str = "source",
                  *, deployed=None) -> dict:
        """
        " All terms of every representation in one condition, with the reference chosen among candidates

        ``lr_for(family, op)`` gives learning rates; ``deployed(family, op)`` (optional) the deployed losses.
        Next to the unaugmented estimators, every representation gets an augmented group estimator (R with
        augmentation, F with ``augmented_views`` views); their gap is the augmentation's estimation gain.
        """
        bundle = self.runner.builders[dataset].bundle(condition, target=target)
        reps = [tuple(r.split(":", 1)) for r in representations]
        estimators, candidates, gains = {}, {}, []
        for family, op in reps:
            lr = lr_for(family, op)
            estimators[(family, op)] = {role: self.estimator(dataset, family, op, condition, lr, role, target)
                                        for role in self.ROLES}
            candidates[f"{family}:{op}"] = estimators[(family, op)]["group"]
            candidates[f"{family}:{op}+aug"] = self._augmented(dataset, family, op, condition, lr, target)
        for augment in (False, True):
            name = "REF:raw" + ("+aug" if augment else "")
            candidates[name] = self.estimator(dataset, "REF", "raw", condition, lr_for("REF", "raw"), "group", target,
                                              trainer={"augment": True} if augment else None)
        any_losses = candidates["REF:raw"]
        weights = bundle.eval_weights.numpy()[any_losses["ids"]]
        val_weights = bundle.eval_weights.numpy()[any_losses["val_ids"]]
        reference_name, reference = self.best_reference(candidates, val_weights)
        rows = []
        for family, op in reps:
            losses = estimators[(family, op)]
            mine = deployed(family, op) if deployed else None
            terms = self.terms(reference, losses["group"], losses["pooled_target"], losses["pooled_erm"], mine, weights)
            row = dict(condition=condition, family=family, op=op, terms=terms.to_dict(),
                       significantly_negative={t: terms.ci[t][1] < 0 for t in ("mismatch", "conflict", "information")})
            if mine is not None:
                row["deployed_ce"] = self.weighted_mean(mine, weights)
            rows.append(row)
            plain, augmented = (self.weighted_mean(c, weights) for c in (losses["group"], candidates[f"{family}:{op}+aug"]))
            gains.append(dict(condition=condition, family=family, op=op, group_ce=plain, augmented_group_ce=augmented,
                              augmentation_gain=plain - augmented))
        everything = list(candidates.values()) + [l for e in estimators.values() for l in e.values()]
        return dict(condition=condition, rows=rows, augmentation=gains, reference=reference_name,
                    reference_val_ce={n: self.weighted_mean(c, val_weights, "val") for n, c in candidates.items()},
                    unconverged=sorted({n for losses in everything for n in self.unconverged(losses)}))

    def _augmented(self, dataset, family, op, condition, lr, target) -> dict:
        if family == "F":
            return self.estimator(dataset, "F", f"{op}-v{self.views}", condition, lr, "group", target)
        return self.estimator(dataset, family, op, condition, lr, "group", target, trainer={"augment": True})

    @staticmethod
    def job(dataset: str, family: str, op: str, condition: str, seed: int, lr: float, role: str,
            target: str = "source", trainer: dict | None = None, compression: dict | None = None,
            prefix: str = "") -> dict:
        tag = "" if not trainer else "-" + "-".join(f"{k}{v}" for k, v in sorted(trainer.items()))
        name = f"{prefix}{dataset}/{condition.replace(':', '-')}/{family}/{op}{tag}/{role}-lr{lr:g}/s{seed}"
        job = dict(name=name, dataset=dataset, family=family, op=op, condition=condition, seed=seed, lr=lr,
                   role=role, target=target)
        if trainer:
            job["trainer"] = dict(trainer)
        if compression:
            job["compression"] = dict(compression)
        return job

    def estimator(self, dataset: str, family: str, op: str, condition: str, lr: float, role: str,
                  target: str = "source", *, trainer: dict | None = None, seeds: list[int] | None = None) -> dict:
        """
        " Ensembled losses of one estimator; ``trainer`` and ``seeds`` override the estimator defaults
        """
        trainer = {**self.trainer, **(trainer or {})}
        jobs = [self.job(dataset, family, op, condition, s, lr, role, target, trainer, prefix="est/")
                for s in (seeds or self.seeds)]
        return self.losses(jobs, ensemble=True, calibrated=bool(trainer.get("calibrate", False)))

    def losses(self, jobs: list[dict], *, ensemble: bool = False, calibrated: bool = False) -> dict:
        """
        " Per-sample test (and, calibrated, validation) NLL ``[seeds or 1, samples]`` with ids and the chosen epochs
        """
        records = [self.runner.run(j) for j in jobs]
        picks = [r["calibrated"] if calibrated else JobRunner.best_checkpoint(r) for r in records]
        ids = records[0]["test_ids"]
        if any(r["test_ids"] != ids for r in records):
            raise RuntimeError("Runs disagree on the test samples")
        nll = np.array([p["test_nll"] for p in picks], dtype=np.float64)
        val = np.array([p["val_nll"] for p in picks], dtype=np.float64) if calibrated else None
        if ensemble:
            nll = self.ensemble(nll)
            val = None if val is None else self.ensemble(val)
        return dict(nll=nll, val_nll=val, ids=ids, val_ids=records[0]["val_ids"], clusters=records[0]["test_clusters"],
                    epochs=[p["epoch"] for p in picks], max_epochs=[r["config"]["epochs"] for r in records],
                    names=[j["name"] for j in jobs])

    @staticmethod
    def ensemble(nll: np.ndarray) -> np.ndarray:
        """
        " ``[1, samples]``: NLL of the mean predicted probability of the true class over the rows
        """
        return DecompositionCalculator.ensemble(nll)

    def unconverged(self, losses: dict) -> list[str]:
        """
        " Runs whose chosen epoch is late in training: a longer run might still improve them
        """
        return [name for name, epoch, cap in zip(losses["names"], losses["epochs"], losses["max_epochs"])
                if epoch > self.converged_fraction * cap]

    @staticmethod
    def best_reference(candidates: dict[str, dict], val_weights: np.ndarray) -> tuple[str, dict]:
        """
        " The candidate estimator of H_k(Y|X) with the lowest weighted validation CE

        Every representation is a function of the raw input, so an estimator on any representation is
        also an estimator on the raw input; the best on validation is the least biased one available.
        """
        scores = {name: float((losses["val_nll"].mean(0) * val_weights).sum() / val_weights.sum())
                  for name, losses in candidates.items()}
        name = min(scores, key=scores.get)
        return name, candidates[name]

    def terms(self, group_x: dict, group_z: dict, pooled_target: dict, pooled_erm: dict, deployed: dict | None,
              weights: np.ndarray, seed: int = 0):
        # Identical losses mean the deployed model is its own estimator: capacity is not identifiable.
        if deployed is not None and deployed["nll"].shape == pooled_erm["nll"].shape \
                and np.array_equal(deployed["nll"], pooled_erm["nll"]):
            deployed = None
        return DecompositionCalculator.compute(
            group_x["nll"], group_z["nll"], pooled_target["nll"], pooled_erm["nll"],
            None if deployed is None else deployed["nll"], weights=weights, clusters=group_x["clusters"],
            bootstrap=self.bootstrap, ci=self.ci, seed=seed)

    @staticmethod
    def weighted_mean(losses: dict, weights: np.ndarray, split: str = "test") -> float:
        nll = losses["nll"] if split == "test" else losses["val_nll"]
        return float((nll.mean(0) * weights).sum() / weights.sum())
