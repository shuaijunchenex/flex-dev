from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import torch

from ...data.camera_imager import CameraImager
from ..image_augmenter import ImageAugmenter
from ..sfl_trainer_abc import AbstractSflTrainer


class SflTrainer_RawImage(AbstractSflTrainer):
    """
    " Compressed raw images uploaded once (R); the server trains the whole network.

    Every image goes through the image codec once (test images too, as at inference); training
    and validation images are charged their exact payload. Without a codec, raw uint8 pixels
    are charged. Augmentation, when enabled, is applied by the server to the decoded images.
    """

    # override
    def _before_train(self):
        images = self.data.images
        if images is None:
            raise RuntimeError("raw_image needs data.images")
        if self.image_codec is not None:
            pixels = images.permute(0, 2, 3, 1).numpy()
            with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
                decoded = list(pool.map(self.image_codec.roundtrip, pixels))
            self.inputs = torch.from_numpy(np.stack([d[0] for d in decoded])).permute(0, 3, 1, 2).contiguous()
            nbytes = np.array([d[1] for d in decoded], dtype=np.int64)
        else:
            self.inputs = images
            nbytes = np.full(len(images), images[0].numel(), dtype=np.int64)
        self.inputs = self.inputs.to(self.device)
        for split in ("train", "val"):
            idx = self.data.indices(split)
            self._charge_per_sample(idx, nbytes[idx.numpy()], "sample" if split == "train" else "val")
        self.model.front_trainable = True
        self.model.front.requires_grad_(True)
        self._build_head()
        params = list(self.model.front.parameters()) + list(self.model.rear.parameters()) + list(self.head.parameters())
        self.optimizer = self._optimizer(params)
        self.augmenter = ImageAugmenter(self.args.seed) if self.args.augment else None
        return

    def _forward(self, idx: torch.Tensor, augment: bool) -> torch.Tensor:
        x = self.inputs[idx.to(self.device)]
        if augment:
            x = self.augmenter(x)
        embedding = self.model.rear(self.model.front(CameraImager.normalize(x)))
        return self._logits(embedding, idx)

    # override
    def _train_epoch(self, epoch: int):
        self.model.train()
        self.head.train()
        for idx in self._batches(self.data.indices("train"), self.args.batch_size, shuffle=True):
            with self._autocast():
                loss = self._loss(self._forward(idx, self.augmenter is not None), idx)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        return

    # override
    def _eval_logits(self, idx, split, epoch):
        self.model.eval()
        self.head.eval()
        out = []
        for batch in self._batches(idx, self.args.eval_batch_size, shuffle=False):
            with self._autocast():
                out.append(self._forward(batch, augment=False).float())
        return torch.cat(out)
