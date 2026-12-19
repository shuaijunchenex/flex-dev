"""Upload complete image files. All train-time augmentation belongs to the server."""
from __future__ import annotations

import torch

from flex.sfl.protocol.one_shot_upload import EncodedUpload, ImageUploadCodec, OneShotUploadClientStrategy


class RawImageClientStrategy(OneShotUploadClientStrategy):
    """An image encoder with no local model."""

    def _configure(self, upload):
        if upload.get("allow_image_upload") is not True:
            raise ValueError("Raw image transmission requires allow_image_upload: true")
        self.codec = ImageUploadCodec.from_config(upload)

    def _encode(self, images, training, sample_ids):
        resources = getattr(self, "_resource_manager", None)
        codec = resources.resource_map.get(self._obj.node_id, "image_codec") if resources else self.codec
        values, payload = [], []
        for pixels in images.permute(0, 2, 3, 1).numpy():
            data, size = codec.encode(pixels)
            values.append(data)
            payload.append(size)
        lengths = torch.tensor([len(data) for data in values], dtype=torch.int64)
        return EncodedUpload(values, lengths, torch.tensor(payload, dtype=torch.int64))
