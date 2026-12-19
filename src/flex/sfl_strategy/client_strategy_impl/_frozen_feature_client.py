"""Upload the outputs of a fixed, pretrained camera front."""
from __future__ import annotations

from hashlib import sha256

import torch

from flex.ml_data_process.camera_imager import CameraImager
from flex.ml_data_process.image_augmenter import ImageAugmenter
from flex.ml_utils.communication import tensor_bytes
from flex.ml_utils.training_utils import TrainingUtils
from flex.sfl.protocol.one_shot_upload import EncodedUpload, OneShotUploadClientStrategy


class FrozenFeatureClientStrategy(OneShotUploadClientStrategy):
    """Keep one front active for the client's entire upload, including evaluation rows."""

    def _configure(self, upload):
        if upload["feature_dtype"] != "fp16" or upload["pooling"] or upload["compression"] != "none":
            raise ValueError("Frozen features require dense unpooled FP16 transmission")
        self._precision = upload["extraction_dtype"]
        if self._precision not in ("fp16", "fp32"):
            raise ValueError("Expected extraction_dtype fp16 or fp32")
        self.views = upload["views"]
        self.include_original = upload["include_original"]
        if type(self.views) is not int or self.views < 1 or type(self.include_original) is not bool:
            raise ValueError("Expected a positive number of views and a boolean include_original")
        self.seed = self._obj.node_var.config_dict["general"]["seed"]
        self._front = None

    @property
    def extraction_dtype(self):
        if self._precision == "fp16" and TrainingUtils.resolve_amp_dtype(self._obj.node_var.device, "fp16") is not None:
            return "fp16"
        return "fp32"

    def _augment(self, images, sample_ids, view):
        # A view must survive reordering, changing K, and resuming from a partial cache.
        augmented = torch.empty_like(images)
        for i, sample_id in enumerate(sample_ids):
            digest = sha256(f"{self.seed}:{view}:{sample_id}".encode()).digest()
            augmenter = ImageAugmenter(int.from_bytes(digest[:8], "big"))
            augmented[i] = augmenter(images[i:i + 1])[0]
        return augmented

    def prepare_encoder(self, visit):
        # 首次未命中后，同一端的训练、验证、测试批次共用一次借用。
        if self._front is None:
            self._front = visit.enter_context(self._resource_manager.borrow_model(self._obj.node_id)).eval()

    def _encode(self, images, training, sample_ids):
        node = self._obj.node_var
        device = torch.device(node.device)
        if self._front is None:
            self._front = node.model.to(device).eval()
        features = []
        use_amp = self.extraction_dtype == "fp16"
        with torch.inference_mode(), torch.autocast(device.type, enabled=use_amp, dtype=torch.float16):
            for view in range(self.views if training else 1):
                original = not training or (self.include_original and view == 0)
                pixels = images if original else self._augment(images, sample_ids, view)
                normalized = CameraImager.normalize(pixels.to(device))
                features.append(self._front(normalized).to(device="cpu", dtype=torch.float16))

        # Rear training can save these tensors for backward, even if the caller runs inference.
        with torch.inference_mode(False):
            values = torch.stack(features, dim=1)
            sizes = torch.full((len(images),), tensor_bytes(values[0]), dtype=torch.int64)
            return EncodedUpload(values, sizes, sizes.clone())

    def finish_upload(self):
        # 借用的副本由 visit 负责归还或在异常时丢弃，只有原流程需要移回 CPU。
        if self._front is self._obj.node_var.model:
            self._front.cpu()
        self._front = None
