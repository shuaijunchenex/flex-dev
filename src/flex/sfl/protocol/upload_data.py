"""Route captured camera rows to upload clients and reconstruct a globally ordered server dataset."""
from __future__ import annotations

import torch

from flex.ml_data_loader.client_data_bundle import ClientDataBundle
from flex.ml_data_process.camera_imager import CameraImager
from flex.ml_data_process.image_augmenter import ImageAugmenter
from .one_shot_upload import ImageUploadCodec


class UploadRows:
    """Read uint8 captures before the regular camera loader augments or normalizes them."""

    def __init__(self, images, client, train_rows, batch_size):
        self.images = images
        self.batch_size = batch_size
        self.data_sample_num = len(train_rows)
        self.rows = {"train": train_rows}
        for split in ("val", "test"):
            self.rows[split] = torch.tensor(
                [i for i in images.evaluation.tolist() if images.clients[i] == client and images.split[i] == split],
                dtype=torch.long)

    def __iter__(self):
        for split, indices in self.rows.items():
            for rows in ClientDataBundle.batches(indices, self.batch_size):
                ids = [self.images.ids[i] for i in rows.tolist()]
                yield split, rows, ids, self.images.images[rows], self.images.labels[rows]


class _ReceivedBatches:
    """Server-only storage. Views are sampled per training example, once per epoch."""

    def __init__(self, rows, batch_size, *, seed=None, augment=False):
        self.batch_size = batch_size
        self.labels = torch.empty(len(rows), dtype=torch.long)
        self.indices = torch.arange(len(rows))
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None
        self.augmenter = ImageAugmenter(seed) if augment else None
        self.values = None

    def store(self, positions, values, labels):
        if self.values is None:
            self.values = values.new_empty((len(self.labels), *values.shape[1:]))
        self.values.index_copy_(0, positions, values)
        self.labels.index_copy_(0, positions, labels)

    def __len__(self):
        return (len(self.labels) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for rows in ClientDataBundle.batches(self.indices, self.batch_size, generator=self.generator):
            if self.values.dtype == torch.uint8:
                x = self.values[rows]
                if self.augmenter is not None:
                    x = self.augmenter(x)
                x = CameraImager.normalize(x)
            else:
                views = self.values.shape[1]
                view = torch.randint(views, (len(rows),), generator=self.generator) if views > 1 else 0
                x = self.values[rows, view].float()
            yield x, self.labels[rows]


class ReceivedCameraData:
    """Store decoded messages in the canonical camera order, independent of client count."""

    def __init__(self, images, config):
        loader, upload = config["data_loader"], config["upload"]
        self.size = loader["size"]
        self.decoder = ImageUploadCodec.from_config(upload) if upload["type"] == "raw_image" else None
        self.data_loader = _ReceivedBatches(images.train, loader["batch_size"], seed=config["general"]["seed"],
                                           augment=config["strategy"]["augment"])
        # Legacy studies score both splits at every epoch. ExDark's test upload
        # stays separate until the selected server checkpoint is restored.
        evaluation = images.evaluation
        self.heldout_loader = None
        if loader.get("catalog") == "exdark":
            rows = {s: torch.tensor([i for i in evaluation.tolist() if images.split[i] == s], dtype=torch.long)
                    for s in ("val", "test")}
            evaluation = rows["val"]
            self.heldout_loader = _ReceivedBatches(rows["test"], loader["test_batch_size"])
        self.test_data_loader = _ReceivedBatches(evaluation, loader["test_batch_size"])
        self.data_sample_num = len(images.train)
        self.positions = torch.empty(len(images.ids), dtype=torch.long)
        self.positions[images.train] = self.data_loader.indices
        self.positions[evaluation] = self.test_data_loader.indices
        if self.heldout_loader is not None:
            self.positions[rows["test"]] = self.heldout_loader.indices
        self.seen = torch.zeros(len(images.ids), dtype=torch.bool)
        self.split = images.split

    def accept(self, split, rows, batch, labels):
        if self.seen[rows].any() or rows.unique().numel() != len(rows):
            raise ValueError("Duplicate camera upload")
        if any(self.split[i] != split for i in rows.tolist()):
            raise ValueError("Upload contains a row from a different split")
        values = batch.values
        if self.decoder is not None:
            values = torch.stack([self.decoder.decode(data, self.size) for data in values])
        target = self.data_loader if split == "train" else self.test_data_loader
        if split == "test" and self.heldout_loader is not None:
            target = self.heldout_loader
        target.store(self.positions[rows], values, labels)
        self.seen[rows] = True

    def check_complete(self):
        if not self.seen.all():
            raise ValueError(f"Missing {int((~self.seen).sum())} camera rows before server training")
