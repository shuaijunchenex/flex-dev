"""Golden parity: the SFL library reproduces test/sfl/rate_entry exactly.

Only this test imports the rate_entry study; library code never does.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))

from flex.ml_data_loader.image_benchmark_data import ImageCatalog, ImageRecord
from flex.ml_data_process.sensor_corruption import SensorCorruption
from flex.ml_utils.communication.codec import FeatureCodec, ImageCodec
from flex.ml_data_loader.camera_split import CameraSplit
from flex.ml_data_process.camera_imager import CameraImager
from flex.ml_models.split.split_mobilenetv2 import NNModel_SplitMobileNetV2
from sfl.rate_entry import codec as rate_codec
from sfl.rate_entry import corruptions as rate_corruptions
from sfl.rate_entry import data as rate_data
from sfl.rate_entry import model as rate_model


def _photo(seed, size=(260, 240)):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (size[1] // 4, size[0] // 4, 3), dtype=np.uint8)
    return np.kron(base, np.ones((4, 4, 1), dtype=np.uint8))


def _office_like_catalog():
    records = {}
    for d in ("amazon", "dslr", "webcam"):
        for c in range(4):
            for i in range(7):
                sid = f"{d}/{c}/{i}.jpg"
                records[sid] = ImageRecord(sid, c, "all", d, _photo(hash(sid) % 1000, (48, 40)))
    return ImageCatalog("office_like", tuple("abcd"), records, "x")


class TestRateEntryParity(unittest.TestCase):
    def test_corruptions_are_pixel_identical(self):
        image = Image.fromarray(_photo(0, (224, 224)))
        for condition in ("clean", "noise:1", "noise:5", "blur:3", "lowlight:5", "pixelate:2"):
            ours = np.asarray(SensorCorruption.apply(image, condition, "amazon/x/1.jpg"))
            theirs = np.asarray(rate_corruptions.apply(image, condition, "amazon/x/1.jpg"))
            np.testing.assert_array_equal(ours, theirs, err_msg=condition)
        self.assertEqual(SensorCorruption.VERSION, rate_corruptions.VERSION)

    def test_camera_image_is_identical(self):
        record = ImageRecord("dslr/a/1.jpg", 0, "all", "dslr", _photo(3))
        for condition in ("clean", "lowlight:3"):
            np.testing.assert_array_equal(CameraImager(workers=1).capture(record, condition),
                                          rate_data.camera_image(record, condition))

    def test_feature_codec_is_identical(self):
        torch.manual_seed(0)
        x = torch.randn(16, 12, 7, 7) * 3 + 1
        lo, hi = rate_codec.calibrate(x)
        for bits, pool in ((8, False), (4, False), (2, True)):
            ours = FeatureCodec(bits, pool).calibrate(x)
            torch.testing.assert_close(ours.lo, lo)
            torch.testing.assert_close(ours.hi, hi)
            op = dict(bits=bits, pool=pool)
            torch.testing.assert_close(ours.transmit(x), rate_codec.transmit(x, op, lo, hi))
            self.assertEqual(ours.batch_payload_bytes(x).tolist(),
                             [rate_codec.payload_bytes(s, op, lo, hi) for s in x])

    def test_image_codec_is_identical(self):
        pixels = _photo(5, (224, 224))
        for codec, res, quality in (("jpeg", 48, 60), ("jpeg", 224, 30), ("webp", 64, 30), ("webp", 128, 90)):
            ours = ImageCodec(codec, res, quality).roundtrip(pixels)
            theirs = rate_codec.image_roundtrip(pixels, dict(codec=codec, res=res, quality=quality))
            np.testing.assert_array_equal(ours[0], theirs[0])
            self.assertEqual(ours[1], theirs[1])

    def test_split_is_identical(self):
        catalog = _office_like_catalog()
        for seed in (0, 3):
            ours = CameraSplit.cell_split(catalog, seed)
            theirs = rate_data.make_split(catalog, seed)
            for key in ("ids", "split", "labels", "domains"):
                self.assertEqual(ours[key], theirs[key], key)

    def test_entries_and_front_outputs_are_identical(self):
        self.assertEqual(NNModel_SplitMobileNetV2.ENTRIES, rate_model.ENTRIES)
        x = torch.randn(2, 3, 224, 224)
        torch.manual_seed(7)
        theirs = rate_model.front_outputs(rate_model.backbone_layers(False), x, {13})[13]
        torch.manual_seed(7)
        ours = torch.nn.Sequential(*NNModel_SplitMobileNetV2.backbone_layers(False)[:14]).eval()
        with torch.no_grad():
            torch.testing.assert_close(ours(x), theirs)


if __name__ == "__main__":
    unittest.main()
