from __future__ import annotations

import numpy as np

from flex.ml_algorithms.decomposition import DecompositionCalculator

from .job_runner import JobRunner


class RealDecomposer:
    """
    " The four-term decomposition on real data, from runs of the SFL trainers.

    Every estimator (the reference and the three estimators of a representation) is an ensemble of
    runs with their own seeds, disjoint from the deployed model's: the ensemble's per-sample log
    loss is that of the averaged predicted probability of the true class. Estimators use the
    estimator trainer settings (``estimators.trainer``, overridden per family by
    ``estimators.family_trainer``) and the calibrated checkpoint with the lowest validation CE. The
    deployed model keeps its own seeds, its uncalibrated outputs and its best-validation-CE checkpoint.

    Families that train the whole network (raw images, the reference) estimate with augmentation like
    their deployed models, otherwise augmentation's gain would land in the capacity term as a negative
    value. Every representation and the reference also get the opposite augmentation setting (frozen
    features: ``augmented_views`` uploaded views), which measures augmentation's estimation gain and
    widens the reference candidates.
    """

    ROLES = ("group", "pooled_target", "pooled_erm")

    def __init__(self, runner: JobRunner, *, bootstrap: int = 1000, ci: float = 0.95, estimators: dict | None = None):
        self.runner, self.bootstrap, self.ci = runner, bootstrap, ci
        cfg = estimators or {}
        self.seeds = [int(s) for s in cfg.get("seeds", [101, 102, 103])]
        self.trainer = dict(cfg.get("trainer", {"calibrate": True, "augment": False}))
        self.family_trainer = {family: dict(t) for family, t in (cfg.get("family_trainer") or {}).items()}
        self.converged_fraction = float(cfg.get("converged_fraction", 0.8))
        self.views = int(cfg.get("augmented_views", 4))
        return

    def trainer_for(self, family: str, override: dict | None = None) -> dict:
        return {**self.trainer, **self.family_trainer.get(family, {}), **(override or {})}

    def condition(self, dataset: str, condition: str, representations: list[str], lr_for, target: str = "source",
                  *, deployed=None) -> dict:
        """
        " All terms of every representation in one condition, with the reference chosen among candidates

        ``lr_for(family, op)`` gives learning rates; ``deployed(family, op)`` (optional) the deployed losses.
        """
        bundle = self.runner.builders[dataset].bundle(condition, target=target)
        reps = [tuple(r.split(":", 1)) for r in representations]
        estimators, candidates, pairs = {}, {}, {}
        for family, op in reps:
            lr = lr_for(family, op)
            estimators[(family, op)] = {role: self.estimator(dataset, family, op, condition, lr, role, target)
                                        for role in self.ROLES}
            pairs[(family, op)] = self._augmentation_pair(dataset, family, op, condition, lr, target,
                                                          estimators[(family, op)]["group"])
        pairs[("reference_images", "raw")] = self._augmentation_pair(dataset, "reference_images", "raw", condition,
                                                                     lr_for("reference_images", "raw"), target)
        for (family, op), (augmented, unaugmented) in pairs.items():
            candidates[f"{family}:{op}"] = unaugmented
            candidates[f"{family}:{op}+aug"] = augmented
        any_losses = candidates["reference_images:raw"]
        weights = bundle.eval_weights.numpy()[any_losses["ids"]]
        val_weights = bundle.eval_weights.numpy()[any_losses["val_ids"]]
        reference_name, reference = self.best_reference(candidates, val_weights)
        rows, gains = [], []
        for family, op in reps:
            losses = estimators[(family, op)]
            mine = deployed(family, op) if deployed else None
            terms = self.terms(reference, losses["group"], losses["pooled_target"], losses["pooled_erm"], mine, weights)
            row = dict(condition=condition, family=family, op=op, terms=terms.to_dict(),
                       significantly_negative={t: terms.ci[t][1] < 0 for t in ("mismatch", "conflict", "information")})
            if mine is not None:
                row["deployed_ce"] = self.weighted_mean(mine, weights)
            rows.append(row)
        for (family, op), (augmented, unaugmented) in pairs.items():
            plain, more = self.weighted_mean(unaugmented, weights), self.weighted_mean(augmented, weights)
            gains.append(dict(condition=condition, family=family, op=op, unaugmented_group_ce=plain,
                              augmented_group_ce=more, augmentation_gain=plain - more,
                              estimator_augmented=bool(self.trainer_for(family).get("augment", False))))
        everything = list(candidates.values()) + [l for e in estimators.values() for l in e.values()]
        return dict(condition=condition, rows=rows, augmentation=gains, reference=reference_name,
                    reference_val_ce={n: self.weighted_mean(c, val_weights, "val") for n, c in candidates.items()},
                    unconverged=sorted({n for losses in everything for n in self.unconverged(losses)}))

    def _augmentation_pair(self, dataset, family, op, condition, lr, target, default=None) -> tuple[dict, dict]:
        """
        " ``(augmented, unaugmented)`` group estimators; ``default`` is the already trained default-setting one
        """
        if family == "frozen_features":
            # The frozen front cannot see augmented images in training; its augmentation is uploading views
            plain = default or self.estimator(dataset, family, op, condition, lr, "group", target)
            return self.estimator(dataset, family, f"{op}-m{self.views}", condition, lr, "group", target), plain
        on = self.trainer_for(family).get("augment", False)
        default = default or self.estimator(dataset, family, op, condition, lr, "group", target)
        other = self.estimator(dataset, family, op, condition, lr, "group", target, trainer={"augment": not on})
        return (default, other) if on else (other, default)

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
        trainer = self.trainer_for(family, trainer)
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
