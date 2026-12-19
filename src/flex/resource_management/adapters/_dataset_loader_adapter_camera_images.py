"""Session-local, device-resident uint8 training images for the camera entry."""
from __future__ import annotations

from copy import copy

import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from flex.ml_data_loader.camera_image_set import CameraImageSet, _CameraRows
from flex.ml_data_loader.loader._dataset_loader_camera_images import CameraBatchCollate, DatasetLoader_CameraImages
from flex.ml_data_process.image_augmenter import ImageAugmenter

from ..dataset_loader_adapter import DatasetLoaderAdapter
from ..resource_manager_args import UnsupportedResources


class DatasetLoaderAdapter_CameraImages(DatasetLoaderAdapter):
    """Pack only training rows and retain each client's sampler and augmenter."""

    def __init__(self, device):
        super().__init__(device)
        self._indices = {}
        self._client_rows = {}

    @staticmethod
    def get_training_index(source: CameraImageSet) -> torch.Tensor:
        """Map global IDs to packed training rows. Evaluation and unused rows stay invalid."""
        images, labels, train, evaluation = source.images, source.labels, source.train, source.evaluation
        if (images.device.type != "cpu" or images.dtype != torch.uint8 or images.ndim != 4
                or images.size(1) != 3 or labels.shape != (len(images),)):
            raise UnsupportedResources("gpu_uint8 requires CPU uint8 [N, 3, H, W] camera images and scalar labels")
        if any(t.device.type != "cpu" or t.dtype != torch.long or t.ndim != 1
               for t in (labels, train, evaluation)):
            raise UnsupportedResources("gpu_uint8 requires one-dimensional CPU long labels and row indices")
        if any(((rows < 0) | (rows >= len(images))).any() for rows in (train, evaluation)):
            raise UnsupportedResources("Camera split contains out-of-range rows")
        if not len(train) or train.unique().numel() != len(train):
            raise UnsupportedResources("Camera training rows must be nonempty and unique")
        index = torch.full((len(images),), -1, dtype=torch.long, device="cpu")
        index[train] = torch.arange(len(train), device="cpu")
        if (index[evaluation] >= 0).any():
            raise UnsupportedResources("Camera training and evaluation rows overlap")
        return index

    @staticmethod
    def is_private_generator(generator) -> bool:
        return (isinstance(generator, torch.Generator) and generator is not torch.default_generator
                and generator.device.type == "cpu")

    def check_loader(self, loader: DatasetLoader_CameraImages) -> None:
        """Validate without constructing an iterator or advancing either client RNG."""
        if type(loader) is not DatasetLoader_CameraImages:
            raise UnsupportedResources("gpu_uint8 requires the camera_images loader")
        dl = loader.data_loader
        if type(dl) is not DataLoader or dl.num_workers != 0:
            raise UnsupportedResources("gpu_uint8 requires a standard DataLoader with num_workers=0")
        if (type(dl.batch_sampler) is not BatchSampler or type(dl.sampler) not in (RandomSampler, SequentialSampler)
                or dl.batch_sampler.sampler is not dl.sampler or dl.sampler.data_source is not dl.dataset):
            raise UnsupportedResources("gpu_uint8 requires the standard camera batch sampler")
        if (not self.is_private_generator(dl.generator)
                or (type(dl.sampler) is RandomSampler and dl.sampler.generator is not dl.generator)):
            raise UnsupportedResources("gpu_uint8 requires a seeded per-client DataLoader generator")
        if type(dl.collate_fn) is not CameraBatchCollate:
            raise UnsupportedResources("gpu_uint8 does not support custom camera collation")
        augmenter = dl.collate_fn.augmenter
        if augmenter is not None and (type(augmenter) is not ImageAugmenter or augmenter.generator is dl.generator
                                      or not self.is_private_generator(augmenter.generator)):
            raise UnsupportedResources("gpu_uint8 requires the original camera augmenter with its own generator")
        source = loader.images
        if (type(source) is not CameraImageSet or type(dl.dataset) is not _CameraRows
                or dl.dataset.images is not source or loader.data_set is not dl.dataset):
            raise UnsupportedResources("gpu_uint8 requires a client subset of the original CameraImageSet")
        if source not in self._indices:
            self._indices[source] = self.get_training_index(source)
        rows = dl.dataset.rows
        if (rows.device.type != "cpu" or rows.dtype != torch.long or rows.ndim != 1
                or not len(rows) or len(rows) != loader.data_sample_num
                or ((rows < 0) | (rows >= len(source.labels))).any()):
            raise UnsupportedResources("Invalid camera client row indices or sample count")
        local = self._indices[source][rows]
        if (local < 0).any():
            raise UnsupportedResources("Camera client contains rows outside the training split")
        self._client_rows[loader] = local.tolist()

    def get_client_indices(self, loader):
        return self._client_rows[loader]

    def get_dataset_key(self, loader):
        return loader.images

    def get_dataset_size(self, loader):
        source = loader.images
        return len(source.train) * (source.images[0].numel() + source.labels.element_size())

    def load_dataset(self, loader):
        source = loader.images
        return (source.images.index_select(0, source.train).to(self.device),
                source.labels.index_select(0, source.train).to(self.device))

    def create_loader(self, loader, dataset, rows):
        dl = loader.data_loader
        augmenter = dl.collate_fn.augmenter

        def collate(batch):
            from flex.ml_data_process.camera_imager import CameraImager

            images, labels = dataset
            ids = torch.tensor(batch, dtype=torch.long, device=images.device)
            pixels = images.index_select(0, ids)
            if augmenter is not None:
                pixels = augmenter(pixels)
            return CameraImager.normalize(pixels), labels.index_select(0, ids)

        # Reuse the DataLoader iterator seed draw as well as its BatchSampler.
        wrapped = copy(loader)
        wrapped._data_loader = DataLoader(rows, batch_sampler=dl.batch_sampler, generator=dl.generator,
                                          collate_fn=collate)
        return wrapped
