from __future__ import annotations

import torch

from ..camera_image_set import CameraImageSet
from ..dataset_loader import DatasetLoader
from ..dataset_loader_args import DatasetLoaderArgs


class CameraBatchCollate:
    """Stack uint8 images, optionally augment them, then normalize the batch."""

    def __init__(self, augment_seed: int | None = None):
        from flex.ml_data_process.image_augmenter import ImageAugmenter

        self.augmenter = None if augment_seed is None else ImageAugmenter(int(augment_seed))
        return

    def __call__(self, samples):
        from flex.ml_data_process.camera_imager import CameraImager

        images = torch.stack([s[0] for s in samples])
        if self.augmenter is not None:
            images = self.augmenter(images)
        return CameraImager.normalize(images), torch.stack([s[1] for s in samples])


class DatasetLoader_CameraImages(DatasetLoader):
    """
    " Loaders over a ``CameraImageSet``: ``data_loader.dataset``, or the images the yaml describes.

    From yaml the set is captured with ``CameraImageSet.capture``: ``catalog`` and ``root`` name the images,
    ``condition`` the sensor condition, and ``split``, ``split_seed``, ``limit``, ``clients``,
    ``clients_per_domain``, ``train_fraction`` (1 or 0.5), ``size``,
    ``resize``, ``classes``, ``domains`` and ``cache_dir`` (relative to the repository root) describe the study
    (see ``capture``). The training
    loader reads ``train_indices`` (default: every training row) in a seeded shuffle and augments when
    ``augment`` is set (``augment_seed``, default ``generator_seed``); the test loader reads the evaluation
    rows in order, unaugmented, ``test_batch_size`` at a time. ``images`` keeps the set for client loaders.
    """

    dataset_name = "camera_images"
    DATASET_KEYS = ("catalog", "classes", "domains", "split", "split_seed", "limit", "val_fraction", "clients",
                    "clients_per_domain", "size", "resize", "train_fraction", "verify_source",
                    "location_count", "train_limit_per_location", "include_empty", "split_files", "images_root",
                    "base_clients", "partition_policy", "partition_version", "partition_seed", "expected_train_count",
                    "assignment_manifest", "assignment_sha256", "assignment_filter", "within_class_sort",
                    "within_class_key", "client_order", "dirichlet_alpha", "high_group_fraction",
                    "high_clients_per_domain", "condition_manifest", "condition_sha256", "condition_filter",
                    "condition_split", "evaluation_condition", "expected_sequences", "source_sha256",
                    "sequence_hash", "preserve_native_evaluation", "annotation_file", "native_splits",
                    "lighting_groups")

    def _create_inner(self, args: DatasetLoaderArgs) -> None:
        images = args.dataset
        if images is None:
            from flex.ml_utils.path_utils import PathUtils

            # Keep manifest filters as ordinary dictionaries, not nested DictPath views.
            fields = args.key_value_dict.dict
            description = {k: fields[k] for k in self.DATASET_KEYS if fields.get(k) is not None}
            cache = args.get("cache_dir", None)
            images = CameraImageSet.capture(dict(description, root=args.root), args.get("condition", "clean"),
                                            PathUtils.resolve_path(cache) if cache else None)
        if not isinstance(images, CameraImageSet):
            raise ValueError("camera_images needs a CameraImageSet (data_loader.dataset) or a dataset description")
        self.images = images
        rows = args.get("train_indices", None)
        rows = images.train if rows is None else torch.as_tensor(rows).long()
        seed = args.get("augment_seed", args.generator_seed)
        if args.get("augment", False) and seed is None:
            raise ValueError("camera_images with augment needs augment_seed or generator_seed")
        self._dataset = images.subset(rows)
        self._test_dataset = images.subset(images.evaluation)
        self.task_type = "cv"
        self.data_sample_num = len(self._dataset)
        self._data_loader = DatasetLoader.create_loader(
            self._dataset, batch_size=args.batch_size, shuffle=args.shuffle, num_workers=args.num_workers,
            collate_fn=CameraBatchCollate(seed if args.get("augment", False) else None),
            generator=self.make_generator(args), pin_memory=args.pin_memory)
        self._test_data_loader = DatasetLoader.create_loader(
            self._test_dataset, batch_size=args.get("test_batch_size", args.batch_size), shuffle=False,
            num_workers=args.num_workers, collate_fn=CameraBatchCollate(), pin_memory=args.pin_memory)
        return
