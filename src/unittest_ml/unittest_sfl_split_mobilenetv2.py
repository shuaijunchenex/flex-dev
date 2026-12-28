import unittest

import torch

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_models.nn_model_factory import NNModelFactory
from flex.ml_models.split.auxiliary_head import AuxiliaryHead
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

    def test_seeded_split_lora_parts_match_fedit(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            fed = NNModelFactory.create(NNModelFactory.create_args(dict(
                name="mobilenet_v2_lora", pretrained=False, num_classes=65,
                lora_rank_conv=8, lora_alpha_conv=8, initialization_seed=3))).eval()
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            expected = fed(x)
        features = list(fed.model.features)
        for entry, n_front in (("E1", 4928), ("E2", 14848), ("E3", 69120)):
            with self.subTest(entry=entry):
                common = dict(cut_entry=entry, num_classes=65, front_trainable=True,
                              front_lora_rank=8, lora_alpha=8, lora_seed=3,
                              initialization_seed=3, backbone_seed=17)
                rng = torch.get_rng_state()
                full = _model(**common, rear_lora_rank=8).eval()
                client = _model(**common, part="front").eval()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                boundary = full.ENTRIES[entry] + 1
                for part, reference in ((client.front, full.front),
                                        (full.front, torch.nn.Sequential(*features[:boundary])),
                                        (full.rear, torch.nn.Sequential(*features[boundary:])),
                                        (full.head, fed.model.classifier)):
                    torch.testing.assert_close(part.state_dict(), reference.state_dict(), atol=0, rtol=0)
                for model, count in ((client, n_front), (full, 231489)):
                    self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), count)
                    for name, p in model.named_parameters():
                        self.assertEqual(p.requires_grad, name.startswith("head.") or
                                         name.endswith(("lora_A", "lora_B")), name)
                with torch.no_grad():
                    torch.testing.assert_close(full.forward_rear(client(x)), expected)

    def test_split_lora_keeps_frozen_features_after_independent_train_calls(self):
        model = _model(front_lora_rank=8, rear_lora_rank=8)
        self.assertFalse(any(p.requires_grad for p in model.front.parameters()))
        model.set_front_trainable().eval()
        front, rear = model.split()
        front.train()
        rear.train()
        self.assertFalse(front.training or rear[0].training)
        self.assertTrue(rear[1][0].training)  # Dropout
        self.assertIs(rear[0], model.rear)
        self.assertIs(rear[1], model.head)
        self.assertEqual(set(rear.state_dict()), {"0." + key for key in model.rear.state_dict()} |
                         {"1." + key for key in model.head.state_dict()})
        before = {name: value.clone() for name, value in model.named_buffers()}
        rear(front(torch.randn(2, 3, 64, 64))).sum().backward()
        torch.testing.assert_close(dict(model.named_buffers()), before, rtol=0, atol=0)
        for name, param in model.named_parameters():
            self.assertEqual(param.grad is not None, param.requires_grad, name)
        rear.eval()
        self.assertFalse(model.head[0].training)

    def test_auxiliary_head_is_local_and_preserves_the_cut(self):
        x = torch.randn(2, 3, 64, 64)
        for entry, channels, hidden in (("E1", 24, 0), ("E2", 32, 0), ("E3", 96, 16), ("E5", 1280, 0)):
            with self.subTest(entry=entry):
                common = dict(cut_entry=entry, front_trainable=True, backbone_seed=0, initialization_seed=7)
                rng = torch.get_rng_state()
                server = _model(**common).eval()
                client = _model(**common, part="front", aux_hidden=hidden).eval()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertFalse(hasattr(server, "aux"))
                self.assertFalse(hasattr(client, "head"))
                self.assertEqual({name.split(".")[0] for name in client.state_dict()}, {"front", "aux"})
                self.assertTrue(all(p.requires_grad for p in client.parameters()))
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(7)
                    reference = AuxiliaryHead(channels, 5, hidden)
                torch.testing.assert_close(client.aux.state_dict(), reference.state_dict(), rtol=0, atol=0)
                activation = client(x)
                torch.testing.assert_close(activation, server.forward_front(x))
                logits = client.aux(activation)
                self.assertEqual(logits.shape, (2, 5))
                logits.sum().backward()
                self.assertTrue(all(p.grad is not None for p in client.parameters()))

    def test_auxiliary_head_requires_nonnegative_width(self):
        with self.assertRaisesRegex(ValueError, "aux_hidden"):
            _model(part="front", aux_hidden=-1)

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
