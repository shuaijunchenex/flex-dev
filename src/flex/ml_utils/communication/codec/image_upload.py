"""Image bitstreams for a client encoder and a separate server decoder."""
from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image
import torch

from .image_codec import ImageCodec


class ImageUploadCodec(ImageCodec):
    """Transmit a complete file and report the legacy payload estimate separately."""

    @classmethod
    def from_config(cls, upload: dict) -> ImageUploadCodec:
        return cls(upload["codec"], upload["resolution"], upload["quality"])

    def encode(self, pixels: np.ndarray) -> tuple[bytes, int]:
        """Return the transmitted bytes and the payload size used in ImageCodec.roundtrip."""
        image = Image.fromarray(pixels)
        if image.size != (self.res, self.res):
            image = image.resize((self.res, self.res), Image.BICUBIC)
        if self.codec == "webp":
            data = self._save(image, format="WEBP", quality=self.quality)
            return data, self.webp_payload(data)

        standard = self._save(image, format="JPEG", quality=self.quality)
        optimized = self._save(image, format="JPEG", quality=self.quality, optimize=True)
        # The smaller complete file need not minimize the header-excluded estimate.
        payload = min(self.jpeg_payload(standard, standard_tables=True),
                      self.jpeg_payload(optimized, standard_tables=False))
        return min(standard, optimized, key=len), payload

    @staticmethod
    def decode(data: bytes, size: int) -> torch.Tensor:
        """Restore an RGB capture as a CPU uint8 CHW tensor before augmentation."""
        with Image.open(BytesIO(data)) as image:
            rgb = image.convert("RGB").resize((size, size), Image.BICUBIC)
            return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).contiguous()
