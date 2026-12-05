import unittest

import torch

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_models.nn_model_factory import NNModelFactory
from flex.sfl.models.split_mobilenetv2 import NNModel_SplitMobileNetV2


def _model(**extra):
    config = dict(name="sfl_mobilenetv2", pretrained=False, num_classes=5, cut_entry="E3")
    config.update(extra)
    return NNModelFactory.create(NNModelFactory.create_args(config))


class TestSplitMobileNetV2(unittest.TestCase):
    def test_cut_shapes(self):
        self.assertEqual(NNModel_SplitMobileNetV2.cut_shape("E3"), (96, 14, 14))
        self.assertEqual(NNModel_SplitMobileNetV2.cut_shape("E4"), (160, 7, 7))
        self.assertEqual(NNModel_SplitMobileNetV2.cut_shape("E5"), (1280,))

    def test_full_equals_rear_of_front(self):
        torch.manual_seed(0)
        model = _model().eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), model.forward_rear(model.forward_front(x))))
            front, rear = model.split()
            self.assertTrue(torch.allclose(model(x), rear(front(x))))
        self.assertEqual(model(x).shape, (2, 5))

    def test_frozen_front_keeps_eval_mode_and_no_grad(self):
        model = _model().train()
        self.assertFalse(model.front.training)
        self.assertTrue(model.rear.training)
        self.assertFalse(any(p.requires_grad for p in model.front.parameters()))
        trainable = _model(front_trainable=True).train()
        self.assertTrue(trainable.front.training)
        self.assertTrue(all(p.requires_grad for p in trainable.front.parameters()))

    def test_parts_hold_only_their_layers(self):
        front = _model(part="front")
        rear = _model(part="rear")
        self.assertFalse(hasattr(front, "rear") or hasattr(front, "head"))
        self.assertFalse(hasattr(rear, "front"))
        z = torch.randn(2, 96, 14, 14)
        self.assertEqual(rear(z).shape, (2, 5))

    def test_unknown_entry_rejected(self):
        with self.assertRaises(ValueError):
            _model(cut_entry="E9")


if __name__ == "__main__":
    unittest.main()
