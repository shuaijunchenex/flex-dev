"""Client contract for a single upload followed by training on the server."""
from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

import torch

from flex.fed_strategy.client_strategy import ClientStrategy
from flex.ml_utils.communication.codec.image_upload import ImageUploadCodec

__all__ = ["EncodedUpload", "ImageUploadCodec", "OneShotUploadClientStrategy"]


@dataclass(frozen=True)
class EncodedUpload:
    """CPU features [N, V, ...] or N complete image files, with per-sample byte counts.

    Both counts include every transmitted view. The runner accounts for labels separately.
    """

    values: torch.Tensor | list[bytes]
    encoded_bytes: torch.Tensor
    payload_bytes: torch.Tensor


class OneShotUploadClientStrategy(ClientStrategy):
    """These clients only encode samples. They have no local optimizer or observation phase."""

    extraction_dtype = None

    def __init__(self, args, client_node):
        super().__init__()
        self.create(args, client_node)

    def _create_inner(self, args, client_node):
        self._obj = client_node
        self._configure(client_node.node_var.config_dict["upload"])
        client_node.node_var.strategy = self

    @abstractmethod
    def _configure(self, upload: dict):
        """Resolve the client's upload settings."""

    def encode(self, images: torch.Tensor, *, training: bool, sample_ids: list[str]) -> EncodedUpload:
        if (images.device.type != "cpu" or images.dtype != torch.uint8 or images.ndim != 4
                or images.shape[1] != 3 or not len(images)):
            raise ValueError("An upload needs a nonempty CPU uint8 batch of RGB images [N, 3, H, W]")
        if len(sample_ids) != len(images):
            raise ValueError("Each image needs a sample ID")
        return self._encode(images, training, sample_ids)

    @abstractmethod
    def _encode(self, images, training, sample_ids) -> EncodedUpload:
        """Encode one batch in the order supplied by the runner."""

    def finish_upload(self):
        """Release device resources after all batches of this client."""

    def run_observation(self):
        raise NotImplementedError("One-shot clients have no observation phase")

    def observation_step(self):
        raise NotImplementedError("One-shot clients have no observation phase")

    def run_local_training(self):
        raise NotImplementedError("One-shot training runs on the server")

    def local_training_step(self):
        raise NotImplementedError("One-shot training runs on the server")
