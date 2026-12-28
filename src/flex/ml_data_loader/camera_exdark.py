"""Build a camera view of ExDark's official splits without resampling images."""
import numpy as np
import torch

from .camera_partition import image_content_digest
from .dataset_loader_args import DatasetLoaderArgs
from .dataset_loader_factory import DatasetLoaderFactory
from .image_benchmark_data import ImageRecord, content_hash


def capture_exdark(cls, dataset, condition, cache_dir):
    if (dataset.get("partition_policy") != "lighting" or dataset.get("partition_version") != "icdcs27_ext_v1"
            or dataset.get("native_splits") != ["train", "val", "test"]
            or dataset.get("preserve_native_evaluation") is not True or condition != "clean"
            or dataset.get("clients_per_domain", 1) != 1 or dataset.get("train_fraction", 1) != 1):
        raise ValueError("ExDark requires natural lighting, all official splits and one client per lighting group")

    args = DatasetLoaderArgs(dict(name="exdark", root=dataset["root"], num_workers=0, shuffle=False,
                                  annotation_file=dataset["annotation_file"], images_root=dataset.get("images_root"),
                                  is_download=False))
    splits = DatasetLoaderFactory.create(args).datasets
    train = splits["train"]
    groups = dataset["lighting_groups"]
    if len(groups) != 10 or len(set(groups)) != 10 or set(groups) != set(train.groups):
        raise ValueError("Expected exactly ten ExDark lighting groups with training samples")
    if not splits["val"].samples or not splits["test"].samples:
        raise ValueError("Both ExDark validation and test sets must be nonempty")
    # Numbering follows the YAML, not lexicographic order of the lighting names.
    clients = {group: f"client.{i:02d}" for i, group in enumerate(groups, 1)}
    rows = [(split, row) for split in dataset["native_splits"] for row in splits[split].samples]
    records = [ImageRecord(row.sample_id, row.label, split, row.group, row.path) for split, row in rows]
    source = image_content_digest(records)
    annotation = content_hash([(split, r.sample_id, r.label, r.group, r.metadata["scene"]) for split, r in rows])
    size, resize = int(dataset.get("size", 224)), int(dataset.get("resize", 256))
    key = content_hash(("exdark", source, annotation, size, resize, condition))
    memory_key = (key, tuple(groups))
    if memory_key in cls._captured:
        return cls._captured[memory_key]

    pixels = cls._pixels(records, condition, size, resize, cache_dir, f"exdark_{key[:16]}")
    n = len(train)
    owners = np.array([clients[r.group] for _, r in rows])
    ids = [r.sample_id for _, r in rows]
    labels = torch.tensor([r.label for _, r in rows])
    images = cls(pixels, labels, torch.arange(n), torch.arange(n, len(rows)), ids=ids,
                 split=[split for split, _ in rows], clients=owners, domains=[r.group for _, r in rows],
                 num_classes=len(train.classes))
    evaluation = rows[n:]
    images.sample_metadata.update(
        train_ids=ids[:n], train_labels=labels[:n].tolist(), train_clients=owners[:n].tolist(),
        evaluation_lighting=[r.group for _, r in evaluation],
        evaluation_scene=[r.metadata["scene"] for _, r in evaluation],
        evaluation_class=[train.classes[r.label] for _, r in evaluation],
        partition=dict(policy="lighting", version=dataset["partition_version"], source_sha256=source,
                       annotation_sha256=annotation, lighting_clients=clients,
                       assignment_sha256=content_hash(list(zip(ids[:n], owners[:n].tolist())))))
    cls._captured[memory_key] = images
    return images
