from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .image_preprocessing import ImagePreprocessing
from .sensor_corruption import SensorCorruption

if TYPE_CHECKING:
    from flex.ml_data_loader.image_benchmark_data import ImageRecord


class CameraImager:
    """Apply resize, center crop and a sensor condition before augmentation."""

    MEAN = ImagePreprocessing.IMAGENET_MEAN
    STD = ImagePreprocessing.IMAGENET_STD

    def __init__(self, size: int = 224, resize: int = 256, workers: int | None = None):
        self.size = size
        self._camera = transforms.Compose(ImagePreprocessing.resize_and_crop(resize, size))
        self.workers = workers or min(16, os.cpu_count() or 1)
        return

    def capture(self, record: ImageRecord, condition: str) -> np.ndarray:
        """Return one uint8 HWC image under the selected sensor condition."""
        if isinstance(record.image, (str, Path)):
            image = ImagePreprocessing.load_rgb(record.image)
        else:
            image = Image.fromarray(np.asarray(record.image, dtype=np.uint8)).convert("RGB")
        image = SensorCorruption.apply(self._camera(image), condition, record.sample_id)
        return np.asarray(image, dtype=np.uint8)

    def capture_batch(self, records: list[ImageRecord], condition: str) -> torch.Tensor:
        """Return uint8 images of shape ``[N, 3, H, W]`` in input order."""
        with ThreadPoolExecutor(self.workers) as pool:
            pixels = list(pool.map(lambda r: self.capture(r, condition), records))
        return torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def normalize(images: torch.Tensor) -> torch.Tensor:
        """Normalize a uint8 batch on its current device."""
        mean = torch.tensor(CameraImager.MEAN, device=images.device).view(1, 3, 1, 1)
        std = torch.tensor(CameraImager.STD, device=images.device).view(1, 3, 1, 1)
        return (images.float() / 255.0 - mean) / std
