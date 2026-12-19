from __future__ import annotations

from pathlib import Path

from ..dataset_loader_args import DatasetLoaderArgs
from ._local_image_splits import LocalImageSample, LocalImageSplitLoader


_CLASSES = ("Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup", "Dog", "Motorbike", "People", "Table")
_LIGHTING = ("low", "ambient", "object", "single", "weak", "strong", "screen", "window", "shadow", "twilight")
_SCENES = ("indoor", "outdoor")
_SPLITS = ("train", "val", "test")
_CLASS_KEYS = {name.casefold() for name in _CLASSES}


class DatasetLoader_ExDark(LocalImageSplitLoader):
    dataset_name = "exdark"

    @staticmethod
    def _contains_classes(directory: Path) -> bool:
        return directory.is_dir() and any(
            path.is_dir() and path.name.casefold() in _CLASS_KEYS for path in directory.iterdir()
        )

    def _create_inner(self, args: DatasetLoaderArgs) -> None:
        root = Path(args.root)
        annotation = self._local_path(root, args.get("annotation_file", "Groundtruth/imageclasslist.txt"))
        if not annotation.is_file():
            raise FileNotFoundError(f"ExDark image-class annotations not found at {annotation}")
        configured_images = args.get("images_root")
        if configured_images:
            images_root = self._local_path(root, configured_images)
        else:
            candidates = (root / "ExDark", root / "images", root)
            images_root = next((candidate for candidate in candidates if self._contains_classes(candidate)), root)
        if not images_root.is_dir():
            raise FileNotFoundError(f"ExDark image directory not found at {images_root}")
        class_dirs = {path.name.casefold(): path for path in images_root.iterdir() if path.is_dir()}
        samples = {name: [] for name in _SPLITS}
        seen = set()
        with annotation.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip() or line.lstrip().startswith("Name |"):
                    continue
                try:
                    name, label_id, lighting_id, scene_id, split_id = line.split()
                    label, lighting, scene, split = (int(x) - 1 for x in (label_id, lighting_id, scene_id, split_id))
                    if not (0 <= label < len(_CLASSES) and 0 <= lighting < len(_LIGHTING)
                            and 0 <= scene < len(_SCENES) and 0 <= split < len(_SPLITS)):
                        raise ValueError("class, light, scene or split ID is out of range")
                    relative = self._image_relative_path(name)
                except ValueError as error:
                    raise ValueError(f"Invalid ExDark row {annotation}:{line_number}: {error}") from error
                cls = _CLASSES[label]
                directory = class_dirs.get(cls.casefold(), images_root / cls)
                path = directory / relative
                if not path.is_file():
                    raise FileNotFoundError(f"ExDark image from {annotation}:{line_number} not found at {path}")
                sample_id = f"{cls}/{relative.as_posix()}"
                if sample_id in seen:
                    raise ValueError(f"Repeated ExDark sample {sample_id!r} in {annotation}")
                seen.add(sample_id)
                samples[_SPLITS[split]].append(LocalImageSample(
                    sample_id, path, label, group=_LIGHTING[lighting],
                    metadata={"lighting": _LIGHTING[lighting], "scene": _SCENES[scene]},
                ))
        self.set_splits(args, samples, list(_CLASSES))
        for dataset in self.datasets.values():
            dataset.lighting_types = [row["lighting"] for row in dataset.metadata]
            dataset.scenes = [row["scene"] for row in dataset.metadata]
