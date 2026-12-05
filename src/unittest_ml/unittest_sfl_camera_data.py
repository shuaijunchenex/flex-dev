import unittest

import numpy as np
import torch

# Init startup path, change current path to test py file folder
#-----------------------------------------------------------------
import os
from startup_init import startup_init_path
startup_init_path(os.path.dirname(os.path.abspath(__file__)))
#-----------------------------------------------------------------

from flex.ml_data_loader.image_benchmark_data import ImageCatalog, ImageRecord
from flex.sfl.data import CameraImager, CameraSplit


def _catalog(domains=("a", "b"), classes=3, per_cell=10, splits=None):
    rng = np.random.default_rng(0)
    records = {}
    for d in domains:
        for c in range(classes):
            for i in range(per_cell):
                sid = f"{d}/{c}/{i}.png"
                split = splits[i % len(splits)] if splits else "all"
                records[sid] = ImageRecord(sid, c, split, None if splits else d,
                                           rng.integers(0, 256, (40, 50, 3), dtype=np.uint8))
    return ImageCatalog("synthetic", tuple(str(c) for c in range(classes)), records, "x")


class TestCameraSplit(unittest.TestCase):
    def test_cell_split_fractions_and_determinism(self):
        catalog = _catalog()
        split = CameraSplit.cell_split(catalog, seed=0)
        self.assertEqual(split, CameraSplit.cell_split(catalog, seed=0))
        self.assertNotEqual(split["split"], CameraSplit.cell_split(catalog, seed=1)["split"])
        counts = {s: split["split"].count(s) for s in ("train", "val", "test")}
        self.assertEqual(counts, dict(train=36, val=12, test=12))
        self.assertEqual(split["clusters"], split["ids"])

    def test_official_split_keeps_test_and_carves_val(self):
        catalog = _catalog(domains=("x",), splits=("train", "train", "train", "train", "val"))
        split = CameraSplit.official_split(catalog, seed=0, val_fraction=0.25)
        by_id = dict(zip(split["ids"], split["split"]))
        for sid, record in catalog.records.items():
            if record.split == "val":
                self.assertEqual(by_id[sid], "test")
            else:
                self.assertIn(by_id[sid], ("train", "val"))
        self.assertEqual(split["split"].count("val"), 6)
        self.assertEqual(set(split["domains"]), {"all"})


class TestCameraImager(unittest.TestCase):
    def test_capture_shape_determinism_and_condition(self):
        catalog = _catalog()
        record = next(iter(catalog.records.values()))
        imager = CameraImager(size=32, resize=36, workers=1)
        clean = imager.capture(record, "clean")
        self.assertEqual(clean.shape, (32, 32, 3))
        noisy = imager.capture(record, "noise:3")
        np.testing.assert_array_equal(noisy, imager.capture(record, "noise:3"))
        self.assertFalse(np.array_equal(noisy, clean))
        batch = imager.capture_batch(list(catalog.records.values())[:4], "blur:1")
        self.assertEqual(batch.shape, (4, 3, 32, 32))
        self.assertEqual(batch.dtype, torch.uint8)
        x = CameraImager.normalize(batch)
        self.assertEqual(x.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
