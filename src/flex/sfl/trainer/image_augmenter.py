from __future__ import annotations

import math

import torch
from torch.nn import functional as F


class ImageAugmenter:
    """
    " Random resized crop (scale 0.35-1, ratio 3/4-4/3) and horizontal flip of uint8 images,
    " identical to the augmentation of ``test/sfl/rate_entry``
    """

    def __init__(self, seed: int):
        self.generator = torch.Generator().manual_seed(seed)
        return

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        n, _, height, width = images.shape
        out = torch.empty_like(images)
        g = self.generator
        for k in range(n):
            area = height * width * torch.empty(1).uniform_(0.35, 1.0, generator=g).item()
            ratio = math.exp(torch.empty(1).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g).item())
            w = min(width, max(1, round(math.sqrt(area * ratio))))
            h = min(height, max(1, round(math.sqrt(area / ratio))))
            i = torch.randint(0, height - h + 1, (1,), generator=g).item()
            j = torch.randint(0, width - w + 1, (1,), generator=g).item()
            crop = F.interpolate(images[k:k + 1, :, i:i + h, j:j + w].float(), size=(height, width),
                                 mode="bilinear", align_corners=False)
            if torch.rand(1, generator=g).item() < 0.5:
                crop = crop.flip(3)
            out[k] = crop.round().clamp(0, 255).to(torch.uint8)[0]
        return out
