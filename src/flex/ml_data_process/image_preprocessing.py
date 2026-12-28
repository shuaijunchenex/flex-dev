"""Common image operations for local datasets and captured camera inputs."""
from pathlib import Path

from PIL import Image
from torchvision import transforms


class ImagePreprocessing:
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    @staticmethod
    def load_rgb(path: str | Path) -> Image.Image:
        with Image.open(path) as source:
            return source.convert("RGB")

    @staticmethod
    def resize_and_crop(resize: int, size: int) -> list:
        return [transforms.Resize(resize), transforms.CenterCrop(size)]
