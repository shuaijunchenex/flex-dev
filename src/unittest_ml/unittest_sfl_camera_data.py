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
from flex.ml_data_loader.camera_split import CameraSplit
from flex.ml_data_process.camera_imager import CameraImager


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

    def test_domains_are_dealt_to_clients_in_proportion(self):
        split = CameraSplit.cell_split(_catalog(classes=4, per_cell=20), seed=0)
        self.assertEqual(CameraSplit.assign_clients(split, "per_domain").tolist(),
                         [f"client.{d}" for d in split["domains"]])
        self.assertEqual(set(CameraSplit.assign_clients(split, "single")), {"client.1"})
        clients = CameraSplit.assign_clients(split, "per_domain", per_domain=3, seed=0)
        np.testing.assert_array_equal(clients, CameraSplit.assign_clients(split, "per_domain", per_domain=3, seed=0))
        train = np.array(split["split"]) == "train"
        labels, domains = np.array(split["labels"]), np.array(split["domains"])
        self.assertEqual(sorted(set(clients)), [f"client.{d}.{j}" for d in ("a", "b") for j in (1, 2, 3)])
        for client in set(clients):
            rows = train & (clients == client)
            self.assertEqual(set(domains[rows]), {client.split(".")[1]})
            self.assertIn(rows.sum(), (16, 17))                           # 48 training images per domain
            self.assertTrue(all(3 <= (labels[rows] == c).sum() <= 5 for c in range(4)))
        with self.assertRaises(ValueError):                               # more clients than training images
            CameraSplit.assign_clients(split, "per_domain", per_domain=49)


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
