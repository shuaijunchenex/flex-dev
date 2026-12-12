import unittest

import numpy as np

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_algorithms.decomposition import DecompositionCalculator, MlpTermFitter, SyntheticDecompositionTask


class TestSyntheticTruth(unittest.TestCase):
    def test_terms_follow_the_construction(self):
        plain = SyntheticDecompositionTask(groups=2, classes=4, dim=8, rank=8, prior_alpha=None,
                                           target_prior="source", seed=0).true_terms(40_000)["terms"]
        self.assertAlmostEqual(plain["information"], 0.0, places=6)
        self.assertAlmostEqual(plain["mismatch"], 0.0, places=6)
        self.assertAlmostEqual(plain["conflict"], 0.0, places=6)

        lossy = SyntheticDecompositionTask(groups=2, classes=4, dim=8, rank=2, noise=0.5, prior_alpha=None,
                                           target_prior="source", seed=0).true_terms(40_000)["terms"]
        self.assertGreater(lossy["information"], 0.05)

        swapped = SyntheticDecompositionTask(groups=2, classes=4, dim=8, rank=8, prior_alpha=None, target_prior="source",
                                             swap_groups=(1,), swap_pairs=((0, 1),), seed=0).true_terms(40_000)["terms"]
        self.assertGreater(swapped["conflict"], 0.05)

        skewed = SyntheticDecompositionTask(groups=2, classes=4, dim=8, rank=8, prior_alpha=0.3,
                                            target_prior="balanced_pooled", seed=0).true_terms(40_000)["terms"]
        self.assertGreater(skewed["mismatch"], 0.02)


class TestDecompositionCalculator(unittest.TestCase):
    def test_terms_are_differences_and_intervals_cover_the_point(self):
        rng = np.random.default_rng(0)
        hx = rng.random((3, 50))
        terms = DecompositionCalculator.compute(hx, hx + 0.3, hx + 0.5, hx + 0.6, hx + 0.9,
                                                bootstrap=200, clusters=np.repeat(np.arange(25), 2))
        self.assertAlmostEqual(terms.information, 0.3)
        self.assertAlmostEqual(terms.conflict, 0.2)
        self.assertAlmostEqual(terms.mismatch, 0.1)
        self.assertAlmostEqual(terms.capacity, 0.3)
        lo, hi = terms.ci["irreducible"]
        self.assertLessEqual(lo, terms.irreducible)
        self.assertGreaterEqual(hi, terms.irreducible)
        with self.assertRaises(ValueError):
            DecompositionCalculator.compute(hx, hx[:, :10], hx, hx)

    def test_ensemble_averages_probabilities_and_mixed_seed_counts_bootstrap(self):
        nll = -np.log(np.array([[0.2, 0.9], [0.6, 0.5]]))
        np.testing.assert_allclose(DecompositionCalculator.ensemble(nll), -np.log([[0.4, 0.7]]))
        rng = np.random.default_rng(0)
        one = rng.random((1, 40))
        terms = DecompositionCalculator.compute(one, one + 0.3, one + 0.5, one + 0.6, rng.random((2, 40)) + 1.0,
                                                bootstrap=100)
        lo, hi = terms.ci["capacity"]
        self.assertLessEqual(lo, terms.capacity)
        self.assertGreaterEqual(hi, terms.capacity)
        self.assertGreater(hi, lo)


class TestEstimatorRecovery(unittest.TestCase):
    def test_mlp_estimators_recover_a_small_task(self):
        task = SyntheticDecompositionTask(groups=2, classes=3, dim=6, rank=2, noise=0.3, prior_alpha=0.5,
                                          target_prior="balanced_pooled", swap_groups=(1,), swap_pairs=((0, 1),), seed=1)
        truth = task.true_terms(60_000)["terms"]
        train, test = task.sample_per_group(3000, seed=2), task.sample(6000, seed=3, target=True)
        fitter = dict(hidden=64, depth=2, epochs=200, lr=3e-3, patience=20)
        nll = {}
        for key, data, grouped, pooled_w in (("group_x", "x", True, False), ("group_z", "z", True, False),
                                             ("pooled_target", "z", False, True), ("pooled_erm", "z", False, None)):
            weights = None if pooled_w is None else task.target_prior_weights(train, pooled=pooled_w)
            model = MlpTermFitter.from_config(fitter, seed=0).fit(
                getattr(train, data), train.y, num_classes=3, groups=train.k if grouped else None, num_groups=2,
                weights=weights)
            nll[key] = model.nll(getattr(test, data), test.y, test.k if grouped else None)
        terms = DecompositionCalculator.compute(**nll)
        for name in ("mismatch", "conflict", "information", "irreducible"):
            self.assertLess(abs(getattr(terms, name) - truth[name]), max(0.05, 0.15 * abs(truth[name])),
                            f"{name}: estimated {getattr(terms, name):.3f}, true {truth[name]:.3f}")


if __name__ == "__main__":
    unittest.main()
