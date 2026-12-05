import copy
import unittest

import numpy as np
import torch
from torch.nn import functional as F

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_models.nn_model_factory import NNModelFactory
from flex.sfl.codec import FeatureCodec, ImageCodec
from flex.sfl.compression import CutCompressorFactory
from flex.sfl.data import CameraImager
from flex.sfl.trainer import SflDataBundle, SflTrainerFactory, TemperatureScaler


def _model(front_trainable=False, cut_entry="E3"):
    config = dict(name="sfl_mobilenetv2", pretrained=False, num_classes=3, cut_entry=cut_entry,
                  front_trainable=front_trainable)
    return NNModelFactory.create(NNModelFactory.create_args(config))


def _bundle(n=24, clients=1, size=32, features=None):
    g = torch.Generator().manual_seed(0)
    split = np.array(["train"] * (n // 2) + ["val"] * (n // 4) + ["test"] * (n - n // 2 - n // 4))
    return SflDataBundle(labels=torch.randint(0, 3, (n,), generator=g), split=split,
                         clients=np.array([f"client.{i % clients + 1}" for i in range(n)]),
                         groups=torch.tensor([i % 2 for i in range(n)]), num_classes=3, num_groups=2,
                         images=torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8, generator=g),
                         features=features)


def _trainer(trainer_type, **extra):
    config = dict(trainer_type=trainer_type, device="cpu", seed=3, epochs=2, batch_size=4, eval_batch_size=8,
                  optimizer={"type": "adamw", "lr": 1e-3, "weight_decay": 1e-4})
    config.update(extra)
    return SflTrainerFactory.create(SflTrainerFactory.create_args({"sfl_trainer": config}))


class TestSflTrainerFactory(unittest.TestCase):
    def test_creates_every_type_and_rejects_unknown(self):
        for kind in ("frozen_cached", "raw_image", "split_round"):
            self.assertEqual(type(_trainer(kind)).__name__.split("_")[-1].lower(), kind.replace("_", ""))
        with self.assertRaises(ValueError):
            _trainer("magic")
        with self.assertRaises(ValueError):
            _trainer("frozen_cached", head="other")


class TestSplitRoundEquivalence(unittest.TestCase):
    def test_single_client_uncompressed_equals_centralized_training(self):
        torch.manual_seed(11)
        model = _model(front_trainable=True)
        reference = copy.deepcopy(model)
        data = _bundle()
        compressor = CutCompressorFactory.create_compressor(
            CutCompressorFactory.create_args({"cut_compression": {"method": "none", "value_dtype": "fp32"}}))
        trainer = _trainer("split_round").set_model(model).set_data(data).set_compressor(compressor)
        record = trainer.train()

        torch.manual_seed(3)
        generator = torch.Generator().manual_seed(3)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=1e-4)
        train = data.indices("train")
        for _ in range(2):
            reference.train()
            order = train[torch.randperm(len(train), generator=generator)]
            for s in range(0, len(order), 4):
                idx = order[s:s + 4]
                logits = reference(CameraImager.normalize(data.images[idx]))
                loss = F.cross_entropy(logits.float(), data.labels[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        for (name, ours), theirs in zip(model.state_dict().items(), reference.state_dict().values()):
            torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-4, msg=name)
        self.assertEqual(len(record.checkpoints), 2)
        per_epoch_up = 12 * 96 * 2 * 2 * 4
        self.assertEqual(record.checkpoints[0]["bytes_by_kind"]["sample"], per_epoch_up)
        self.assertEqual(record.checkpoints[1]["bytes_by_kind"]["grad"], 2 * per_epoch_up)


class TestSflTrainers(unittest.TestCase):
    def test_frozen_cached_charges_features_once(self):
        torch.manual_seed(0)
        model = _model()
        with torch.no_grad():
            features = model.front(CameraImager.normalize(_bundle().images))
        data = _bundle(features=features)
        codec = FeatureCodec(4).calibrate(features[data.indices("train")])
        record = _trainer("frozen_cached").set_model(model).set_data(data).set_feature_codec(codec).train()
        expected = codec.batch_payload_bytes(features)
        first, last = record.checkpoints[0], record.checkpoints[-1]
        self.assertEqual(first["bytes_by_kind"]["sample"], int(expected[data.indices("train")].sum()))
        self.assertEqual(first["bytes"], last["bytes"])
        self.assertEqual(len(last["test_nll"]), len(data.indices("test")))
        self.assertTrue(np.isfinite(last["test_ce"]))

    def test_group_conditional_head_and_target_weights(self):
        torch.manual_seed(0)
        model = _model(cut_entry="E5")
        data = _bundle(features=torch.randn(24, 1280))
        data.train_weights = torch.rand(24) + 0.5
        trainer = _trainer("frozen_cached", head="group_conditional", sample_weighting="target")
        record = trainer.set_model(model).set_data(data).train()
        self.assertEqual(trainer.head.linear.out_features, 6)
        self.assertTrue(np.isfinite(record.checkpoints[-1]["val_ce"]))

    def test_raw_image_charges_codec_bytes(self):
        torch.manual_seed(0)
        data = _bundle()
        codec = ImageCodec("jpeg", 24, 60)
        record = _trainer("raw_image", augment=True).set_model(_model()).set_data(data).set_image_codec(codec).train()
        expected = sum(codec.roundtrip(data.images[i].permute(1, 2, 0).numpy())[1] for i in data.indices("train"))
        self.assertEqual(record.checkpoints[0]["bytes_by_kind"]["sample"], expected)

    def test_split_round_with_clients_charges_sync_and_validation(self):
        torch.manual_seed(0)
        data = _bundle(clients=2)
        compressor = CutCompressorFactory.create_compressor(
            CutCompressorFactory.create_args({"cut_compression": {"method": "rand_topk", "ratio": 0.1}}))
        trainer = _trainer("split_round").set_model(_model()).set_data(data).set_compressor(compressor)
        record = trainer.train()
        kinds = record.checkpoints[-1]["bytes_by_kind"]
        self.assertEqual(kinds["sync"], trainer.sync_bytes * 3 / 1)  # up twice and down once per client, averaged
        self.assertGreater(kinds["val"], 0)
        self.assertGreater(kinds["grad"], 0)

    def test_multi_view_frozen_features_charge_every_view(self):
        torch.manual_seed(0)
        model = _model()
        base = _bundle()
        train = base.indices("train")
        with torch.no_grad():
            features = model.front(CameraImager.normalize(base.images))
            views = torch.stack([features[train] + 0.1 * (v + 1) for v in range(3)])
        codec = FeatureCodec(8).calibrate(features[train])
        data = _bundle(features=features)
        data.feature_views = views
        twin = copy.deepcopy(model)
        record = _trainer("frozen_cached").set_model(model).set_data(data).set_feature_codec(codec).train()
        kinds = record.checkpoints[0]["bytes_by_kind"]
        self.assertEqual(kinds["sample"], sum(int(codec.batch_payload_bytes(v).sum()) for v in views))
        self.assertEqual(kinds["val"], int(codec.batch_payload_bytes(features)[data.indices("val")].sum()))
        single = _trainer("frozen_cached").set_model(twin).set_data(_bundle(features=features)) \
            .set_feature_codec(codec).train()
        self.assertNotEqual(record.checkpoints[-1]["test_nll"], single.checkpoints[-1]["test_nll"])

    def test_calibration_keeps_the_best_calibrated_epoch(self):
        torch.manual_seed(0)
        model = _model()
        with torch.no_grad():
            features = model.front(CameraImager.normalize(_bundle().images))
        data = _bundle(features=features)
        record = _trainer("frozen_cached", calibrate=True, epochs=3).set_model(model).set_data(data).train()
        best = min(record.checkpoints, key=lambda c: (c["val_ce_cal"], c["epoch"]))
        self.assertEqual(record.calibrated["epoch"], best["epoch"])
        self.assertEqual(len(record.calibrated["test_nll"]), len(data.indices("test")))
        self.assertEqual(len(record.calibrated["val_nll"]), len(data.indices("val")))
        self.assertLessEqual(best["val_ce_cal"], best["val_ce"] + 1e-6)


class TestTemperatureScaler(unittest.TestCase):
    def test_overconfident_logits_are_cooled_and_the_loss_drops(self):
        g = torch.Generator().manual_seed(0)
        labels = torch.randint(0, 4, (400,), generator=g)
        logits = torch.randn(400, 4, generator=g)
        logits[torch.arange(400), labels] += 1.0
        hot = 8 * logits
        temperature = TemperatureScaler.fit(hot, labels)
        self.assertGreater(temperature, 2)
        self.assertLess(TemperatureScaler.nll(hot, labels, temperature).mean(), F.cross_entropy(hot, labels))


if __name__ == "__main__":
    unittest.main()
