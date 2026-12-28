from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass
class SyntheticSample:
    x: np.ndarray
    z: np.ndarray
    y: np.ndarray
    k: np.ndarray


class SyntheticDecompositionTask:
    """
    " A task whose decomposition terms are known exactly.

    Group ``k`` draws ``y`` from its label prior and ``x ~ N(mu[sigma_k(y)], I_d)``; ``sigma_k``
    swaps label pairs in the concept-shifted groups (same input, different label). The uploaded
    representation is ``z = A x + noise * e`` with orthonormal rows ``A`` (rank ``rank``), so
    ``z | y, k ~ N(A mu[sigma_k(y)], (1 + noise^2) I_rank)`` and every posterior is exact.

    The training pool weights groups by ``source_weights`` with priors ``priors``. The target is one of:

    - ``source``: the training pool itself;
    - ``balanced_pooled``: classes uniform, and within a class the groups as in the pool
      (``P_T(k|y) = P_S(k|y)``), i.e. a class-balanced test set drawn from the union of clients. It
      only puts mass where the pool has data, so every term is identifiable;
    - ``balanced``: every group class-balanced; groups that lack a class make their per-group terms
      unidentifiable from data (kept for illustration).
    """

    def __init__(self, *, groups: int = 4, classes: int = 10, dim: int = 64, rank: int = 64, noise: float = 0.0,
                 separation: float = 3.0, prior_alpha: float | None = 1.0, target_prior: str = "balanced_pooled",
                 swap_groups: tuple = (), swap_pairs: tuple = (), source_weights=None, target_weights=None,
                 seed: int = 0):
        if rank > dim:
            raise ValueError("rank must not exceed dim")
        rng = np.random.default_rng(seed)
        self.groups, self.classes, self.dim, self.rank, self.noise = groups, classes, dim, rank, noise
        self.means = rng.normal(size=(classes, dim)) * separation / np.sqrt(dim)
        q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        self.projection = q[:rank]
        if prior_alpha is None:
            self.priors = np.full((groups, classes), 1.0 / classes)
        else:
            self.priors = rng.dirichlet(np.full(classes, prior_alpha), size=groups)
        self.source_weights = np.full(groups, 1.0 / groups) if source_weights is None else np.asarray(source_weights, float)
        self.target_weights = np.full(groups, 1.0 / groups) if target_weights is None else np.asarray(target_weights, float)
        if target_prior == "balanced":
            self.target_priors = np.full((groups, classes), 1.0 / classes)
        elif target_prior == "source":
            self.target_priors = self.priors.copy()
        elif target_prior == "balanced_pooled":
            joint = self.source_weights[:, None] * self.priors
            joint = joint / joint.sum()
            class_mass = joint.sum(0)
            target_joint = np.where(class_mass > 0, joint / np.maximum(class_mass, 1e-300), 0.0)
            target_joint = target_joint / target_joint.sum()
            self.target_weights = target_joint.sum(1)
            self.target_priors = target_joint / self.target_weights[:, None]
        else:
            raise ValueError(f"Unknown target_prior: {target_prior}")
        self.permutations = np.tile(np.arange(classes), (groups, 1))
        for k in swap_groups:
            for a, b in swap_pairs:
                self.permutations[k, [a, b]] = self.permutations[k, [b, a]]
        return

    def sample(self, n: int, seed: int, target: bool = False) -> SyntheticSample:
        """
        " ``n`` draws from the training pool (``target=False``) or the target distribution
        """
        rng = np.random.default_rng(seed)
        weights, priors = (self.target_weights, self.target_priors) if target else (self.source_weights, self.priors)
        k = rng.choice(self.groups, size=n, p=weights / weights.sum())
        y = np.array([rng.choice(self.classes, p=priors[g]) for g in k])
        x = self.means[self.permutations[k, y]] + rng.normal(size=(n, self.dim))
        z = x @ self.projection.T + self.noise * rng.normal(size=(n, self.rank))
        return SyntheticSample(x=x, z=z, y=y, k=k)

    def sample_per_group(self, n_per_group: int, seed: int) -> SyntheticSample:
        """
        " A training pool with exactly ``n_per_group`` samples per group (client shards)
        """
        rng = np.random.default_rng(seed)
        k = np.repeat(np.arange(self.groups), n_per_group)
        y = np.array([rng.choice(self.classes, p=self.priors[g]) for g in k])
        x = self.means[self.permutations[k, y]] + rng.normal(size=(len(k), self.dim))
        z = x @ self.projection.T + self.noise * rng.normal(size=(len(k), self.rank))
        return SyntheticSample(x=x, z=z, y=y, k=k)

    def _class_loglik(self, data: np.ndarray, centers: np.ndarray, variance: float) -> np.ndarray:
        """
        " ``log N(data; centers[c], variance I)`` up to a constant shared by all classes, ``[n, c]``
        """
        d2 = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        return -0.5 * d2 / variance

    def _group_loglik(self, data: np.ndarray, on_z: bool) -> np.ndarray:
        """
        " ``[n, groups, classes]`` log p(data | y, k) up to a shared constant
        """
        centers = self.means @ self.projection.T if on_z else self.means
        variance = 1.0 + self.noise ** 2 if on_z else 1.0
        base = self._class_loglik(data, centers, variance)
        return np.stack([base[:, self.permutations[g]] for g in range(self.groups)], 1)

    def posteriors(self, sample: SyntheticSample) -> dict[str, np.ndarray]:
        """
        " Exact log posteriors of the true labels: per-group on x and z, target and pool mixtures on z
        """
        n = len(sample.y)
        rows = np.arange(n)
        with np.errstate(divide="ignore"):
            log_tp, log_tw = np.log(self.target_priors), np.log(self.target_weights)
            log_sp, log_sw = np.log(self.priors), np.log(self.source_weights)
        lx = self._group_loglik(sample.x, on_z=False)[rows, sample.k]
        lz_all = self._group_loglik(sample.z, on_z=True)
        lz = lz_all[rows, sample.k]
        tp = log_tp[sample.k]

        def log_post(joint):
            return joint[rows, sample.y] - logsumexp(joint, axis=1)

        target_joint = logsumexp(lz_all + log_tw[None, :, None] + log_tp[None], axis=1)
        source_joint = logsumexp(lz_all + log_sw[None, :, None] + log_sp[None], axis=1)
        return dict(group_x=log_post(lx + tp), group_z=log_post(lz + tp),
                    pooled_target=log_post(target_joint), pooled_erm=log_post(source_joint))

    def true_terms(self, samples: int = 200_000, seed: int = 12345, chunk: int = 20_000) -> dict:
        """
        " Monte Carlo of the exact terms over the target distribution; also returns the MC standard errors
        " and the exact risks of the four Bayes predictors (``risks["pooled_erm"]`` is R_T(p_S))
        """
        sums = {key: [] for key in ("group_x", "group_z", "pooled_target", "pooled_erm")}
        for i, s in enumerate(range(0, samples, chunk)):
            post = self.posteriors(self.sample(min(chunk, samples - s), seed + i, target=True))
            for key, value in post.items():
                sums[key].append(-value)
        losses = {key: np.concatenate(v) for key, v in sums.items()}
        mean = {key: v.mean() for key, v in losses.items()}
        terms = dict(mismatch=mean["pooled_erm"] - mean["pooled_target"],
                     conflict=mean["pooled_target"] - mean["group_z"],
                     information=mean["group_z"] - mean["group_x"], irreducible=mean["group_x"])
        diffs = dict(mismatch=losses["pooled_erm"] - losses["pooled_target"],
                     conflict=losses["pooled_target"] - losses["group_z"],
                     information=losses["group_z"] - losses["group_x"], irreducible=losses["group_x"])
        se = {key: float(v.std() / np.sqrt(len(v))) for key, v in diffs.items()}
        return dict(terms={k: float(v) for k, v in terms.items()}, se=se, risks={k: float(v) for k, v in mean.items()})

    def target_prior_weights(self, sample: SyntheticSample, pooled: bool) -> np.ndarray:
        """
        " Importance weights that turn the training pool into the target: within-group label prior,
        " and for pooled estimators also the group weights
        """
        w = self.target_priors[sample.k, sample.y] / self.priors[sample.k, sample.y]
        if pooled:
            w = w * self.target_weights[sample.k] / self.source_weights[sample.k]
        return w
