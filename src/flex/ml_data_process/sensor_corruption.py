from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


class SensorCorruption:
    """
    " Sensor conditions applied to a camera image.

    A condition is ``"clean"`` or ``"<kind>:<severity>"`` with severity 1..5. Noise, defocus
    blur and pixelation follow the ImageNet-C definitions (Hendrycks & Dietterich, 2019);
    low light (ImageNet-C has none) scales the exposure and adds read noise. Random noise
    depends only on the condition and the sample id, so every rebuild is pixel-identical.
    """

    NOISE = (0.08, 0.12, 0.18, 0.26, 0.38)
    DEFOCUS = ((3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5))
    PIXELATE = (0.6, 0.5, 0.4, 0.3, 0.25)
    LOWLIGHT = ((0.5, 0.02), (0.4, 0.03), (0.3, 0.04), (0.2, 0.05), (0.12, 0.06))
    KINDS = ("noise", "blur", "lowlight", "pixelate")
    VERSION = 1

    @staticmethod
    def parse(condition: str) -> tuple[str, int]:
        """
        " Return ``(kind, severity)``; ``("clean", 0)`` for the clean condition
        """
        if condition == "clean":
            return "clean", 0
        kind, severity = condition.split(":")
        severity = int(severity)
        if kind not in SensorCorruption.KINDS or not 1 <= severity <= 5:
            raise ValueError(f"Unknown condition: {condition}")
        return kind, severity

    @staticmethod
    def apply(image: Image.Image, condition: str, sample_id: str) -> Image.Image:
        """
        " Return the image as the client's sensor would capture it
        """
        kind, severity = SensorCorruption.parse(condition)
        if kind == "clean":
            return image
        if kind == "pixelate":
            width, height = image.size
            c = SensorCorruption.PIXELATE[severity - 1]
            small = image.resize((max(1, int(width * c)), max(1, int(height * c))), Image.BOX)
            return small.resize((width, height), Image.BOX)
        x = np.asarray(image, dtype=np.float64) / 255.0
        if kind == "noise":
            noise = SensorCorruption._rng(condition, sample_id).normal(0.0, SensorCorruption.NOISE[severity - 1], x.shape)
            return SensorCorruption._image(x + noise)
        if kind == "blur":
            kernel = SensorCorruption._disk(*SensorCorruption.DEFOCUS[severity - 1])
            return SensorCorruption._image(np.stack([fftconvolve(x[..., c], kernel, mode="same") for c in range(3)], -1))
        scale, sigma = SensorCorruption.LOWLIGHT[severity - 1]
        return SensorCorruption._image(x * scale + SensorCorruption._rng(condition, sample_id).normal(0.0, sigma, x.shape))

    @staticmethod
    def _rng(condition: str, sample_id: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{condition}:{sample_id}".encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))

    @staticmethod
    def _disk(radius: int, alias: float) -> np.ndarray:
        span = np.arange(-8, 9) if radius <= 8 else np.arange(-radius, radius + 1)
        x, y = np.meshgrid(span, span)
        kernel = ((x ** 2 + y ** 2) <= radius ** 2).astype(np.float64)
        return gaussian_filter(kernel / kernel.sum(), alias)

    @staticmethod
    def _image(pixels: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(pixels * 255.0 + 0.5, 0, 255).astype(np.uint8))
