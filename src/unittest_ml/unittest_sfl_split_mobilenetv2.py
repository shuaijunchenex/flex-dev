import unittest

import torch

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_models.nn_model_factory import NNModelFactory
from flex.ml_models.split.split_mobilenetv2 import NNModel_SplitMobileNetV2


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

    def test_split_lora_trains_the_federated_lora_factors_and_starts_as_the_dense_model(self):
        torch.manual_seed(0)
        dense = _model(cut_entry="E2")
        torch.manual_seed(0)
        lora = _model(cut_entry="E2", front_lora_rank=8, rear_lora_rank=8, lora_seed=3).set_front_trainable().train()
        self.assertFalse(lora.front.training or lora.rear.training)        # frozen BatchNorm statistics
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(lora.eval()(x), dense.eval()(x))      # B starts at zero; same head
        federated = NNModelFactory.create(NNModelFactory.create_args(dict(
            name="mobilenet_v2_lora", pretrained=False, num_classes=5, lora_rank_conv=8, lora_alpha_conv=8,
            initialization_seed=3)))
        cut = NNModel_SplitMobileNetV2.ENTRIES["E2"] + 1

        def feature_name(name):                                              # front.i / rear.j -> features.k
            side, index, rest = name.split(".", 2)
            return f"{int(index) + (cut if side == 'rear' else 0)}.{rest}"

        ours = {feature_name(n): p for n, p in lora.named_parameters() if p.requires_grad and not n.startswith("head")}
        theirs = {n[len("model.features."):]: p for n, p in federated.named_parameters()
                  if p.requires_grad and n.startswith("model.features.")}
        self.assertEqual(set(ours), set(theirs))
        self.assertEqual(len(ours), 2 * 34)
        for name in ours:
            if name.endswith("lora_A"):
                torch.testing.assert_close(ours[name], theirs[name], msg=name)
        self.assertTrue(all(p.requires_grad for p in lora.head.parameters()))


if __name__ == "__main__":
    unittest.main()
