"""Content-addressed batches of frozen features or complete encoded images."""
from __future__ import annotations

import hashlib
import os
import pickle
import time
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from PIL import Image

from flex.ml_data_loader.image_benchmark_data import content_hash
from flex.ml_data_process.sensor_corruption import SensorCorruption
from flex.sfl.protocol.one_shot_upload import EncodedUpload


class UploadCache:
    """One instance per frozen encoder, shared files across compatible runs.

    Ordered sample IDs, labels and captured pixels identify each batch. Changing the
    server optimizer, number of epochs or output directory does not change the upload.
    """

    SCHEMA = 1
    _CAPTURE = ("catalog", "classes", "domains", "condition", "size", "resize", "split_seed", "augment")

    def __init__(self, root: Path, *, enabled: bool, upload: dict, seed: int,
                 model_config: dict | None, model: torch.nn.Module | None,
                 extraction_dtype: str | None, data_config: dict, model_digest: dict | None = None):
        self.root = Path(root)
        self.enabled = enabled
        self.upload = dict(upload)
        self.features = upload["type"] == "frozen_feature"
        if self.features and model is None:
            raise ValueError("Frozen uploads require the actual feature extractor")
        if not self.features and (upload["type"] != "raw_image" or upload.get("allow_image_upload") is not True):
            raise ValueError("Raw image transmission requires allow_image_upload: true")
        if enabled:
            # 资源映射已核对过冻结权重时，直接复用同一份摘要，保持磁盘缓存键不变。
            weights = model_digest
            if self.features and weights is None:
                weights = self.get_model_digest(model)
            self.profile = content_hash(dict(
                schema=self.SCHEMA, upload=upload, seed=seed, extraction_dtype=extraction_dtype,
                model=model_config if self.features else None, weights=weights,
                capture={k: data_config[k] for k in self._CAPTURE if k in data_config},
                corruption=SensorCorruption.VERSION,
            ))

    @classmethod
    def get_model_digest(cls, model):
        return {k: cls._digest(v) for k, v in model.state_dict().items()}

    @staticmethod
    def _digest(tensor: torch.Tensor) -> tuple:
        # A trailing unit stride also handles scalar BN counters and strided singletons.
        raw = tensor.detach().cpu().contiguous().unsqueeze(-1).view(torch.uint8).numpy()
        return str(tensor.dtype), tuple(tensor.shape), hashlib.sha256(raw).hexdigest()

    def get_or_encode(self, encoder, images: torch.Tensor, labels: torch.Tensor, *,
                      training: bool, sample_ids: list[str]) -> tuple[EncodedUpload, bool]:
        n = len(sample_ids)
        if (not n or len(set(sample_ids)) != n or images.dtype != torch.uint8 or images.device.type != "cpu"
                or images.ndim != 4 or not images.numel()
                or images.shape[:2] != (n, 3) or labels.shape != (n,)):
            raise ValueError("Upload requires one RGB uint8 image and label per unique sample ID")
        views = self.upload["views"] if self.features and training else 1
        if self.enabled:
            key = content_hash(dict(profile=self.profile, training=training, ids=sample_ids,
                                    images=self._digest(images), labels=self._digest(labels)))
            path = self.root / f"{key}.pt"
            cached = self._read(path, key, n, views)
            if cached is not None:
                return cached, True

        batch = encoder(images, training=training, sample_ids=sample_ids)
        self._validate(batch, n, views)
        if self.enabled:
            self._write(path, key, batch)
        return batch, False

    def _validate(self, batch: EncodedUpload, n: int, views: int):
        values, lengths, payload = batch.values, batch.encoded_bytes, batch.payload_bytes
        for counts in (lengths, payload):
            if (not isinstance(counts, torch.Tensor) or counts.device.type != "cpu"
                    or counts.dtype != torch.int64 or counts.shape != (n,) or (counts <= 0).any()):
                raise ValueError("Expected positive CPU int64 byte counts per sample")
        if self.features:
            if (not isinstance(values, torch.Tensor) or values.device.type != "cpu"
                    or values.dtype != torch.float16 or values.ndim < 3 or values.shape[:2] != (n, views)
                    or not values.numel() or not torch.isfinite(values).all()):
                raise ValueError("Expected finite CPU FP16 features with the configured sample and view counts")
            if (lengths != values[0].numel() * values.element_size()).any() or not torch.equal(lengths, payload):
                raise ValueError("Feature bytes must cover all uploaded views")
        else:
            if not isinstance(values, list) or len(values) != n or (payload > lengths).any():
                raise ValueError("Expected one complete encoded image per sample")
            for data, size in zip(values, lengths.tolist()):
                if not isinstance(data, bytes) or len(data) != size:
                    raise ValueError("Encoded image byte count differs from its file size")
                with Image.open(BytesIO(data), formats=[self.upload["codec"].upper()]) as image:
                    if image.size != (self.upload["resolution"],) * 2:
                        raise ValueError("Unexpected encoded image resolution")

    @classmethod
    def _checksum(cls, key: str, batch: EncodedUpload) -> str:
        values = batch.values
        digest = cls._digest(values) if isinstance(values, torch.Tensor) else [
            hashlib.sha256(data).hexdigest() for data in values]
        return content_hash((key, digest, cls._digest(batch.encoded_bytes), cls._digest(batch.payload_bytes)))

    def _read(self, path: Path, key: str, n: int, views: int) -> EncodedUpload | None:
        try:
            with torch.inference_mode(False):
                saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["key"] != key:
                return None
            values = saved["values"]
            if not self.features:
                if not isinstance(values, list) or len(values) != n or any(
                        data.dtype != torch.uint8 or data.ndim != 1 for data in values):
                    return None
                values = [data.numpy().tobytes() for data in values]
            batch = EncodedUpload(values, saved["encoded_bytes"], saved["payload_bytes"])
            self._validate(batch, n, views)
            return batch if saved["checksum"] == self._checksum(key, batch) else None
        except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, AttributeError, KeyError,
                IndexError, ValueError, TypeError, OverflowError):
            # Missing, truncated or incompatible files can be regenerated from the captured batch.
            return None

    def _write(self, path: Path, key: str, batch: EncodedUpload):
        # PyTorch 2.3 weights_only cannot deserialize Python bytes. Store each file as uint8.
        values = batch.values if self.features else [
            torch.frombuffer(bytearray(data), dtype=torch.uint8) for data in batch.values]
        record = dict(key=key, checksum=self._checksum(key, batch), values=values,
                      encoded_bytes=batch.encoded_bytes, payload_bytes=batch.payload_bytes)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False)
        partial = Path(stream.name)
        try:
            with stream:
                torch.save(record, stream)
            # Windows may deny both replacement and reopening during a concurrent rename.
            # Accept a competing writer only after verifying its key, shape and checksum.
            for delay in (0.01, 0.03, 0.09, None):
                try:
                    os.replace(partial, path)
                    return
                except PermissionError:
                    if delay is not None:
                        time.sleep(delay)
                    views = batch.values.shape[1] if self.features else 1
                    if self._read(path, key, len(batch.encoded_bytes), views) is not None:
                        return
                    if delay is None:
                        raise
        finally:
            partial.unlink(missing_ok=True)
