from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from flex.ml_data_loader.image_benchmark_data import ImageRecord
from flex.ml_data_process.sensor_corruption import SensorCorruption


class CameraImager:
    """
    " The image a client's sensor captures: resize, center crop, then a sensor condition.
    """

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, size: int = 224, resize: int = 256, workers: int | None = None):
        self.size = size
        self._camera = transforms.Compose([transforms.Resize(resize), transforms.CenterCrop(size)])
        self.workers = workers or min(16, os.cpu_count() or 1)
        return

    def capture(self, record: ImageRecord, condition: str) -> np.ndarray:
        """
        " uint8 HWC image of ``record`` under ``condition``
        """
        if isinstance(record.image, (str, Path)):
            with Image.open(record.image) as source:
                image = source.convert("RGB")
        else:
            image = Image.fromarray(np.asarray(record.image, dtype=np.uint8)).convert("RGB")
        image = SensorCorruption.apply(self._camera(image), condition, record.sample_id)
        return np.asarray(image, dtype=np.uint8)

    def capture_batch(self, records: list[ImageRecord], condition: str) -> torch.Tensor:
        """
        " uint8 ``[N, 3, H, W]`` images of ``records`` under ``condition``
        """
        with ThreadPoolExecutor(self.workers) as pool:
            pixels = list(pool.map(lambda r: self.capture(r, condition), records))
        return torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def normalize(images: torch.Tensor) -> torch.Tensor:
        """
        " uint8 ``[N, 3, H, W]`` on any device to the network's input
        """
        mean = torch.tensor(CameraImager.MEAN, device=images.device).view(1, 3, 1, 1)
        std = torch.tensor(CameraImager.STD, device=images.device).view(1, 3, 1, 1)
        return (images.float() / 255.0 - mean) / std
