"""Adapt one type of prepared FLEX loader without advancing its sampling state."""
from abc import ABC, abstractmethod

import torch


class DatasetLoaderAdapter(ABC):
    def __init__(self, device):
        self.device = torch.device(device)

    @staticmethod
    def get_dataset_view(loader):
        """Return the existing client view without copying data or touching its RNG."""
        dataset = getattr(loader, "data_set", None)
        if isinstance(dataset, torch.utils.data.Subset):
            # FedSS partitions reference one dataset with per-read augmentation.
            return loader, dataset.dataset, dataset.indices
        source = getattr(loader, "images", dataset if dataset is not None else loader)
        return loader, source, getattr(dataset, "rows", None)

    @abstractmethod
    def check_loader(self, loader):
        """Validate the client partition before any device allocation."""

    @abstractmethod
    def get_client_indices(self, loader):
        """Return the validated client indices in the shared dataset."""

    @abstractmethod
    def get_dataset_key(self, loader):
        """Identify the underlying dataset within this loader type."""

    @abstractmethod
    def get_dataset_size(self, loader):
        """Return the number of bytes to reserve for one copy."""

    @abstractmethod
    def load_dataset(self, loader):
        """Copy the shared training data to the target device."""

    @abstractmethod
    def create_loader(self, loader, dataset, rows):
        """Return a client view preserving the original loader's random streams."""
