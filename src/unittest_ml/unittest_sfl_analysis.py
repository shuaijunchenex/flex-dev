import unittest

import numpy as np

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_utils.analysis import DeviceCost, FrontierAnalyzer
from flex.ml_data_process.target_weighting import TargetWeighting


class TestDeviceCost(unittest.TestCase):
    def test_mobilenetv2_forward_macs_match_the_published_count(self):
        from torch import nn

        from flex.ml_models.split.split_mobilenetv2 import NNModel_SplitMobileNetV2

        backbone = nn.Sequential(*NNModel_SplitMobileNetV2.backbone_layers(pretrained=False))
        macs = DeviceCost.forward_macs(backbone, 224)
        self.assertTrue(290e6 < macs < 310e6, macs)              # about 300 M multiply-adds
        self.assertEqual(DeviceCost.per_sample("model_per_round", 10, full_macs=macs, lora=True), 20 * macs)
        self.assertEqual(DeviceCost.per_sample("frozen_once", 10, front_macs=5, views=4), 20)

    def test_training_memory_counts_what_autograd_keeps_per_sample(self):
        import torch
        from torch import nn

        torch.manual_seed(0)
        # 3 x 2 x 2 images: the first layer keeps its 12 inputs, the ReLU its 16 outputs (shared with the second layer)
        model = nn.Sequential(nn.Flatten(), nn.Linear(12, 16), nn.ReLU(), nn.Linear(16, 4))
        memory = DeviceCost.training_memory(model, 2, batch=8, extra_per_sample=10)
        trainable = 4 * (12 * 16 + 16 + 16 * 4 + 4)
        self.assertEqual(memory["activations_per_sample"], 4 * (12 + 16) + 10)
        self.assertEqual(memory["total"], trainable + 3 * trainable + 8 * memory["activations_per_sample"])
        half = DeviceCost.saved_activation_bytes(model, 2, amp=True)
        self.assertEqual(half["per_sample"], 2 * (12 + 16))        # bf16 under autocast
        self.assertEqual(half["fixed"], 2 * 16 * 4)                # bf16 weight copy the second layer's input gradient needs
        model[1].requires_grad_(False)                             # a frozen first layer keeps nothing
        self.assertEqual(DeviceCost.saved_activation_bytes(model, 2), dict(per_sample=4 * 16, fixed=0))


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
            self.runs.append(dict(family="frozen_features", op="E5-b8", seed=seed,
                                  checkpoints=[_checkpoint(1, 100, 0.9, good)]))
            self.runs.append(dict(family="trainable_front", op="none", seed=seed,
                                  checkpoints=[_checkpoint(1, 1000, 0.5, bad), _checkpoint(2, 2000, 0.95, good)]))

    def test_selection_respects_budget_and_validation(self):
        analyzer = FrontierAnalyzer(self.runs, bootstrap=100)
        self.assertIsNone(analyzer.select("trainable_front", 500))
        self.assertEqual(analyzer.select("trainable_front", 1500).epoch, 1)
        self.assertEqual(analyzer.select(("frozen_features", "trainable_front"), 1500).family, "frozen_features")
        self.assertEqual(analyzer.select(("frozen_features", "trainable_front"), 5000).family, "trainable_front")

    def test_comparison_and_classification(self):
        analyzer = FrontierAnalyzer(self.runs, bootstrap=200)
        f, t = analyzer.select("frozen_features", 1500), analyzer.select("trainable_front", 1500)
        comparison = analyzer.compare(f, t)
        self.assertAlmostEqual(comparison["diff"], 0.5)
        self.assertEqual(FrontierAnalyzer.classify(comparison, 0.02, 0.01), "superior")
        same = analyzer.compare(f, analyzer.select("trainable_front", 5000))
        self.assertEqual(FrontierAnalyzer.classify(same, 0.02, 0.01), "noninferior")


if __name__ == "__main__":
    unittest.main()
