from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class DecompositionTerms:
    """
    " The four terms (in nats) and the irreducible risk; ``ci`` maps a term to its interval
    """
    capacity: float | None          # (1) R_T(f) - R_T(p_S)
    mismatch: float                 # (2) E_T KL(P_T(y|z) || P_S(y|z))
    conflict: float                 # (3) I_T(Y; K | Z)
    information: float              # (4) sum_k w_k [H_k(Y|Z) - H_k(Y|X)]
    irreducible: float              # sum_k w_k H_k(Y|X)
    ci: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class DecompositionCalculator:
    """
    " Terms from per-sample log losses of four (or five) estimators on the same target samples.

    Inputs are arrays ``[seeds, samples]`` (a single seed may be 1-D):

    - ``group_x``: group-conditional model on the raw input (estimates H_k(Y|X));
    - ``group_z``: group-conditional model on the representation (H_k(Y|Z));
    - ``pooled_target``: pooled model trained with target weights (H_T(Y|Z));
    - ``pooled_erm``: pooled ERM on the training pool (R_T(p_S));
    - ``deployed``: the deployed global model (R_T(f)), optional.

    ``weights`` are the target weights of the test samples. Intervals resample seeds and image
    clusters together (percentile bootstrap); when the arrays hold different numbers of seeds (an
    ensemble has one row), each array resamples its own rows.
    """

    TERMS = ("capacity", "mismatch", "conflict", "information", "irreducible")

    @staticmethod
    def ensemble(nll) -> np.ndarray:
        """
        " ``[1, samples]``: NLL of the mean predicted probability of the true class over the rows (models)
        """
        nll = np.atleast_2d(np.asarray(nll, dtype=np.float64))
        return -(np.logaddexp.reduce(-nll, axis=0) - np.log(len(nll)))[None]

    @staticmethod
    def compute(group_x, group_z, pooled_target, pooled_erm, deployed=None, *, weights=None,
                clusters=None, bootstrap: int = 0, ci: float = 0.95, seed: int = 0) -> DecompositionTerms:
        arrays = [np.atleast_2d(np.asarray(a, dtype=np.float64)) for a in (group_x, group_z, pooled_target, pooled_erm)]
        if deployed is not None:
            arrays.append(np.atleast_2d(np.asarray(deployed, dtype=np.float64)))
        n = arrays[0].shape[1]
        if any(a.shape[1] != n for a in arrays):
            raise ValueError("All loss arrays must cover the same samples")
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
        point = DecompositionCalculator._terms([a.mean(0) for a in arrays], w)
        terms = DecompositionTerms(**point)
        if bootstrap:
            terms.ci = DecompositionCalculator._bootstrap(arrays, w, clusters, bootstrap, ci, seed)
        return terms

    @staticmethod
    def _terms(losses, w) -> dict:
        means = [float((loss * w).sum() / w.sum()) for loss in losses]
        h_x, h_z, h_t, r_s = means[:4]
        return dict(capacity=means[4] - r_s if len(means) > 4 else None, mismatch=r_s - h_t,
                    conflict=h_t - h_z, information=h_z - h_x, irreducible=h_x)

    @staticmethod
    def _bootstrap(arrays, w, clusters, rounds, ci, seed) -> dict:
        rng = np.random.default_rng(seed)
        n = arrays[0].shape[1]
        rows = [a.shape[0] for a in arrays]
        paired = len(set(rows)) == 1      # same seeds in every array: resample them together
        clusters = np.arange(n) if clusters is None else np.asarray(clusters)
        names, members = np.unique(clusters, return_inverse=True)
        draws = {t: [] for t in DecompositionCalculator.TERMS}
        for _ in range(rounds):
            picked = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[members]
            if paired:
                seed_rows = rng.integers(0, rows[0], rows[0])
                losses = [a[seed_rows].mean(0) for a in arrays]
            else:
                losses = [a[rng.integers(0, a.shape[0], a.shape[0])].mean(0) for a in arrays]
            for term, value in DecompositionCalculator._terms(losses, w * picked).items():
                if value is not None:
                    draws[term].append(value)
        tail = (1 - ci) / 2 * 100
        return {t: [float(np.percentile(v, tail)), float(np.percentile(v, 100 - tail))]
                for t, v in draws.items() if v}
