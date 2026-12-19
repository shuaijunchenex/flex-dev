from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import json
from pathlib import Path

from torchvision.datasets.folder import IMG_EXTENSIONS

from ..dataset_loader_args import DatasetLoaderArgs
from ._local_image_splits import LocalImageSample, LocalImageSplitLoader


_SPLITS = ("train", "cis_val", "cis_test", "trans_val", "trans_test")


class DatasetLoader_CCT20(LocalImageSplitLoader):
    dataset_name = "cct20"
    split_aliases = {"validation": "cis_val", "val": "cis_val", "test": "cis_test", "trans_validation": "trans_val"}

    @classmethod
    def _split_files(cls, root: Path, configured: Mapping | None) -> dict[str, Path]:
        if configured is not None:
            if not isinstance(configured, Mapping):
                raise ValueError("CCT-20 split_files must map split names to local JSON files")
            files = {name: cls._local_path(root, path) for name, path in configured.items()}
            if "train" not in files or not files.keys() <= set(_SPLITS) or len(files) < 2:
                raise ValueError(f"CCT-20 split_files must name train and at least one evaluation split from {_SPLITS}")
        else:
            folders = (root / "eccv_18_annotation_files", root / "annotations", root)
            files = {}
            for name in _SPLITS:
                filenames = (f"{name}_annotations.json", f"{name}.json")
                candidates = [folder / filename for folder in folders for filename in filenames]
                files[name] = next((path for path in candidates if path.is_file()), candidates[0])
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(f"CCT-20 split annotations not found at {path}")
        return files

    def _create_inner(self, args: DatasetLoaderArgs) -> None:
        root = Path(args.root)
        files = self._split_files(root, args.get("split_files"))
        configured_images = args.get("images_root")
        if configured_images:
            images_root = self._local_path(root, configured_images)
        else:
            conventional = (root / "images", root / "eccv_18_all_images_sm", root / "eccv_18_all_images")
            images_root = next((path for path in conventional if path.is_dir()), root)
        if not images_root.is_dir():
            raise FileNotFoundError(f"CCT-20 image directory not found at {images_root}")

        policy = args.get("sequence_policy", "sequence_safe")
        if policy not in {"official", "sequence_safe"}:
            raise ValueError("CCT-20 sequence_policy must be 'official' or 'sequence_safe'")

        category_names: dict[int, str] = {}
        records = {}
        seen_ids = set()
        cluster_splits = defaultdict(set)
        self.skipped_counts = {}
        image_index = None
        for split, metadata_path in files.items():
            with metadata_path.open(encoding="utf-8-sig") as handle:
                data = json.load(handle)
            for category in data["categories"]:
                category_id, category_name = int(category["id"]), category["name"]
                if category_names.setdefault(category_id, category_name) != category_name:
                    raise ValueError(f"CCT-20 category {category_id} conflicts across split files")
            image_labels = defaultdict(set)
            for annotation in data["annotations"]:
                image_labels[str(annotation["image_id"])].add(int(annotation["category_id"]))

            rows = []
            skipped = {"unlabeled": 0, "multiple_categories": 0, "empty": 0}
            for image in data["images"]:
                sample_id = str(image["id"])
                if sample_id in seen_ids:
                    raise ValueError(f"Repeated CCT-20 image ID {sample_id!r} in {metadata_path}")
                seen_ids.add(sample_id)
                location = str(image["location"])
                sequence = image.get("seq_id")
                if sequence is None or sequence == "":
                    if policy == "sequence_safe":
                        raise ValueError(f"CCT-20 image {sample_id!r} is missing seq_id in {metadata_path}")
                    cluster = f"{location}/image/{sample_id}"
                else:
                    cluster = f"{location}/{sequence}"
                cluster_splits[cluster].add(split)

                categories = image_labels.get(sample_id, ())
                if not categories:
                    skipped["unlabeled"] += 1
                    continue
                if len(categories) > 1:
                    skipped["multiple_categories"] += 1
                    continue
                category = next(iter(categories))
                if category not in category_names:
                    raise ValueError(f"Unknown CCT-20 category {category} for image {sample_id!r} in {metadata_path}")
                if category_names[category].casefold() == "empty" and not args.get("include_empty", False):
                    skipped["empty"] += 1
                    continue

                name = self._image_relative_path(image["file_name"])
                path = images_root / name
                if not path.is_file():
                    if image_index is None:
                        image_index = defaultdict(list)
                        for candidate in images_root.rglob("*"):
                            if candidate.suffix.lower() in IMG_EXTENSIONS and candidate.is_file():
                                image_index[candidate.name].append(candidate)
                    matches = image_index.get(name.name, ())
                    if len(matches) != 1:
                        raise FileNotFoundError(f"Expected one CCT-20 image named {name} under {images_root}, found {len(matches)}")
                    path = matches[0]
                rows.append((sample_id, path, category, location, cluster, image))
            records[split] = rows
            self.skipped_counts[split] = skipped

        self.sequence_overlaps = {cluster: tuple(sorted(splits)) for cluster, splits in cluster_splits.items() if len(splits) > 1}
        dropped = []
        if policy == "sequence_safe":
            for cluster, splits in self.sequence_overlaps.items():
                if len(set(splits) - {"train"}) > 1:
                    raise ValueError(f"CCT-20 sequence {cluster!r} overlaps evaluation splits: {', '.join(splits)}")
            dropped = [row[0] for row in records["train"] if row[4] in self.sequence_overlaps]
            records["train"] = [row for row in records["train"] if row[4] not in self.sequence_overlaps]
        self.dropped_train_sample_ids = tuple(sorted(dropped))

        used_categories = sorted({row[2] for rows in records.values() for row in rows})
        classes = [category_names[category] for category in used_categories]
        labels = {category: index for index, category in enumerate(used_categories)}
        samples = {
            split: [LocalImageSample(
                sample_id, path, labels[category], location, location, location, cluster,
                metadata={"location": meta["location"], "seq_id": meta.get("seq_id"),
                          "datetime": meta.get("datetime") or meta.get("date_captured"),
                          "frame_num": meta.get("frame_num"), "seq_num_frames": meta.get("seq_num_frames"),
                          "category_id": category},
            ) for sample_id, path, category, location, cluster, meta in rows]
            for split, rows in records.items()
        }
        monitor = next((split for split in ("cis_val", "trans_val", "cis_test", "trans_test") if samples.get(split)), "cis_val")
        final = "cis_test" if samples.get("cis_test") else "trans_test"
        self.set_splits(args, samples, classes, default_monitor=monitor, default_final=final, keep_aspect=True)
        for dataset in self.datasets.values():
            dataset.location_ids = [row["location"] for row in dataset.metadata]
            dataset.sequence_ids = [row["seq_id"] for row in dataset.metadata]
