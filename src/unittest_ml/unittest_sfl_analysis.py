import unittest

import numpy as np

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.sfl.analysis import FrontierAnalyzer
from flex.sfl.decomposition import TargetWeighting


def _checkpoint(epoch, nbytes, val, correct):
    return dict(epoch=epoch, bytes={"total": {"mean": nbytes}}, val_acc=val, test_correct=correct,
                test_nll=[1.0 - c for c in correct])


class TestTargetWeighting(unittest.TestCase):
    def test_source_target_gives_unit_weights(self):
        labels = np.array([0, 0, 1, 1, 0, 1])
        groups = np.array([0, 1, 0, 1, 0, 1])
        split = np.array(["train"] * 4 + ["test"] * 2)
        w = TargetWeighting.compute(labels, groups, split, 2, 2, "source")
        np.testing.assert_allclose(w["pooled"][:4], 1.0)
        np.testing.assert_allclose(w["within_group"][:4], 1.0)

    def test_balanced_pooled_reweights_classes_and_keeps_support(self):
        labels = np.array([0, 0, 0, 1] + [0, 1])
        groups = np.array([0, 0, 1, 1] + [0, 1])
        split = np.array(["train"] * 4 + ["test"] * 2)
        source, target = TargetWeighting.joints(labels, groups, split, 2, 2, "balanced_pooled")
        np.testing.assert_allclose(target.sum(0), [0.5, 0.5])
        self.assertEqual(target[0, 1], 0.0)  # group 0 never had class 1
        w = TargetWeighting.compute(labels, groups, split, 2, 2, "balanced_pooled")
        train = w["pooled"][:4]
        # The weighted training pool is class-balanced.
        self.assertAlmostEqual(train[labels[:4] == 0].sum(), train[labels[:4] == 1].sum())
        with self.assertRaises(ValueError):
            TargetWeighting.joints(labels, groups, split, 2, 2, "magic")


class TestFrontierAnalyzer(unittest.TestCase):
    def setUp(self):
        good, bad = [1] * 40, [1] * 20 + [0] * 20
        self.runs = []
        for seed in (1, 2):
            self.runs.append(dict(family="F", op="E5-b8", seed=seed,
                                  checkpoints=[_checkpoint(1, 100, 0.9, good)]))
            self.runs.append(dict(family="T", op="none", seed=seed,
                                  checkpoints=[_checkpoint(1, 1000, 0.5, bad), _checkpoint(2, 2000, 0.95, good)]))

    def test_selection_respects_budget_and_validation(self):
        analyzer = FrontierAnalyzer(self.runs, bootstrap=100)
        self.assertIsNone(analyzer.select("T", 500))
        self.assertEqual(analyzer.select("T", 1500).epoch, 1)
        self.assertEqual(analyzer.select(("F", "T"), 1500).family, "F")
        self.assertEqual(analyzer.select(("F", "T"), 5000).family, "T")

    def test_comparison_and_classification(self):
        analyzer = FrontierAnalyzer(self.runs, bootstrap=200)
        f, t = analyzer.select("F", 1500), analyzer.select("T", 1500)
        comparison = analyzer.compare(f, t)
        self.assertAlmostEqual(comparison["diff"], 0.5)
        self.assertEqual(FrontierAnalyzer.classify(comparison, 0.02, 0.01), "superior")
        same = analyzer.compare(f, analyzer.select("T", 5000))
        self.assertEqual(FrontierAnalyzer.classify(same, 0.02, 0.01), "noninferior")


if __name__ == "__main__":
    unittest.main()
