import unittest

import torch
from torch.nn import functional as F

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_data_loader import CameraImageSet, DatasetLoaderArgs, DatasetLoaderFactory
from flex.ml_models.nn_model_factory import NNModelFactory
from flex.model_trainer import SampleModelEvaluator
from flex.ml_data_process.camera_imager import CameraImager


def _images(n=12, size=32):
    g = torch.Generator().manual_seed(0)
    images = torch.randint(0, 256, (n, 3, size, size), dtype=torch.uint8, generator=g)
    labels = torch.randint(0, 3, (n,), generator=g)
    return CameraImageSet(images, labels, train=torch.arange(0, 8), evaluation=torch.tensor([10, 8, 11, 9]))


def _loader(images, **extra):
    config = dict(name="camera_images", task_type="cv", dataset=images, batch_size=4, num_workers=0, **extra)
    return DatasetLoaderFactory.create(DatasetLoaderArgs(config))


class TestCameraImagesLoader(unittest.TestCase):
    def test_training_rows_are_normalized_and_the_test_rows_keep_their_order(self):
        images = _images()
        loader = _loader(images, train_indices=torch.tensor([0, 2, 4]), shuffle=False)
        self.assertEqual(loader.data_sample_num, 3)
        x, y = next(iter(loader.data_loader))
        torch.testing.assert_close(x, CameraImager.normalize(images.images[[0, 2, 4]]))
        test_x, test_y = next(iter(loader.test_data_loader))
        torch.testing.assert_close(test_y, images.labels[[10, 8, 11, 9]])
        torch.testing.assert_close(test_x, CameraImager.normalize(images.images[[10, 8, 11, 9]]))

    def test_augmentation_and_shuffle_follow_their_seeds(self):
        images = _images()

        def first_batch(seed):
            return next(iter(_loader(images, augment=True, generator_seed=seed).data_loader))[0]

        torch.testing.assert_close(first_batch(5), first_batch(5))
        self.assertFalse(torch.equal(first_batch(5), first_batch(6)))
        with self.assertRaises(ValueError):
            _loader(images, augment=True)

    def test_configs_holding_the_images_never_copy_them(self):
        import copy

        images = _images()
        self.assertIs(copy.deepcopy({"dataset": images})["dataset"], images)
        self.assertIn("8 train", repr(images))

    def test_each_client_trains_on_its_own_training_rows(self):
        images = _images()
        images.clients = torch.tensor([0, 1] * 6).numpy().astype(str)
        self.assertEqual(images.client_ids, ["0", "1"])
        torch.testing.assert_close(images.client_rows("1"), torch.tensor([1, 3, 5, 7]))


class TestMobileNetV2LoRA(unittest.TestCase):
    def test_pretrained_models_start_from_the_imagenet_backbone(self):
        from pathlib import Path
        from urllib.parse import urlparse

        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        url = MobileNet_V2_Weights.IMAGENET1K_V2.url
        if not (Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(url).path).name).is_file():
            self.skipTest("ImageNet MobileNetV2 weights are not cached")
        reference = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2).features[0][0].weight
        for name in ("mobilenet_v2", "mobilenet_v2_lora"):
            config = dict(name=name, pretrained=True, weights="IMAGENET1K_V2", num_classes=5, initialization_seed=1)
            model = NNModelFactory.create(NNModelFactory.create_args(config))
            torch.testing.assert_close(model.model.features[0][0].weight, reference, msg=name)
            twin = NNModelFactory.create(NNModelFactory.create_args(config))
            torch.testing.assert_close(model.model.classifier[1].weight, twin.model.classifier[1].weight, msg=name)

    def test_lora_factors_and_classifier_train_and_start_from_the_pretrained_function(self):
        config = dict(name="mobilenet_v2_lora", pretrained=False, num_classes=5, lora_rank_conv=4, initialization_seed=3)
        lora = NNModelFactory.create(NNModelFactory.create_args(config))
        trainable = [n for n, p in lora.named_parameters() if p.requires_grad]
        self.assertEqual(sum(n.endswith("lora_A") for n in trainable), 34)
        self.assertEqual(len(trainable), 2 * 34 + 2)
        self.assertFalse(lora.train().model.features.training)       # frozen BatchNorm statistics
        twin = NNModelFactory.create(NNModelFactory.create_args(config))
        for (name, a), b in zip(lora.state_dict().items(), twin.state_dict().values()):
            torch.testing.assert_close(a, b, msg=name)                # the seed fixes the factors and the head
        with torch.no_grad():
            for module in lora.modules():
                if hasattr(module, "lora_B"):
                    self.assertEqual(float(module.lora_B.abs().sum()), 0.0)

class TestFfaLora(unittest.TestCase):
    """FFA-LoRA (Sun et al., ICLR 2024) through the ffa_lora strategies, the ffalora aggregation and the metered runner."""

    @staticmethod
    def _lora():
        config = dict(name="mobilenet_v2_lora", pretrained=False, num_classes=5, lora_rank_conv=4, initialization_seed=3)
        return NNModelFactory.create(NNModelFactory.create_args(config))

    def test_the_client_trains_b_and_the_classifier_with_a_fixed(self):
        from flex.fed_strategy.client_strategy_impl._ffa_lora_client import FfaLoraClientTrainingStrategy

        model = self._lora()
        FfaLoraClientTrainingStrategy(None, None)._prepare_training_model(model)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertEqual(sum(n.endswith("lora_B") for n in trainable), 34)
        self.assertEqual(len(trainable), 34 + 2)                     # B factors and the classifier
        before = {k: v.clone() for k, v in model.state_dict().items()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        model.train()(torch.randn(2, 3, 32, 32)).sum().backward()
        optimizer.step()
        after = model.state_dict()
        self.assertTrue(all(torch.equal(before[k], after[k]) for k in after if k.endswith("lora_A")))
        self.assertTrue(any(not torch.equal(before[k], after[k]) for k in after if k.endswith("lora_B")))

    def test_the_metered_runner_does_not_exchange_fixed_entries(self):
        from flex.fed_strategy.runner_strategy_impl._fedavg_metered_runner_strategy import FedAvgMeteredRunnerStrategy

        keys = FedAvgMeteredRunnerStrategy.synchronized_keys(self._lora())
        fixed = FedAvgMeteredRunnerStrategy.synchronized_keys(self._lora(), ("lora_A",))
        self.assertEqual(sum(k.endswith("lora_A") for k in keys), 34)
        self.assertEqual(sorted(fixed), sorted(k for k in keys if not k.endswith("lora_A")))

    def test_the_aggregation_keeps_the_shared_a_and_averages_the_rest(self):
        from flex.fl_algorithms.aggregation.fed_aggregator_facotry import FedAggregatorFactory

        aggregator = FedAggregatorFactory.create_aggregator(FedAggregatorFactory.create_args(
            {"aggregation": {"method": "ffalora", "device": "cpu"}}))
        a = torch.randn(4, 6)
        states = [{"m.lora_A": a.clone(), "m.lora_B": torch.full((6, 4), float(i)), "bn.num_batches_tracked":
                   torch.tensor(10, dtype=torch.long)} for i in (1, 3)]
        merged = aggregator.aggregate([{"updated_weights": s, "train_record": {"data_sample_num": n}}
                                       for s, n in zip(states, (1, 3))])
        torch.testing.assert_close(merged["m.lora_A"], a)
        torch.testing.assert_close(merged["m.lora_B"], torch.full((6, 4), 2.5))
        self.assertEqual(merged["bn.num_batches_tracked"].dtype, torch.long)
        self.assertEqual(int(merged["bn.num_batches_tracked"]), 10)


class TestSampleModelEvaluator(unittest.TestCase):
    def test_per_sample_results_match_the_evaluation(self):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 3))
        loader = _loader(_images())
        evaluator = SampleModelEvaluator(model, loader, device="cpu")
        metrics = evaluator.evaluate()
        x, y = next(iter(loader.test_data_loader))
        with torch.no_grad():
            logits = model(x)
        samples = evaluator.latest_samples
        torch.testing.assert_close(samples["nll"], F.cross_entropy(logits, y, reduction="none"), atol=1e-2, rtol=1e-2)
        self.assertAlmostEqual(float(samples["correct"].mean()), metrics["accuracy"])


if __name__ == "__main__":
    unittest.main()
