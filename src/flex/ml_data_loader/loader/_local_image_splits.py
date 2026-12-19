from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from flex.ml_data_process.image_preprocessing import ImagePreprocessing
from ..dataset_loader import DatasetLoader
from ..dataset_loader_args import DatasetLoaderArgs


@dataclass(frozen=True)
class LocalImageSample:
    sample_id: str
    path: Path
    label: int
    domain: str | None = None
    client_id: str | None = None
    group: str | None = None
    cluster: str | None = None
    metadata: dict = field(default_factory=dict)


class LocalImageDataset(Dataset):
    """Decode local images lazily, keeping grouping metadata out of the batch."""

    def __init__(self, samples: list[LocalImageSample], classes: list[str], split: str, transform):
        self.samples = sorted(samples, key=lambda sample: sample.sample_id)
        self.classes = list(classes)
        self.class_to_idx = {name: index for index, name in enumerate(classes)}
        self.split = split
        self.transform = transform
        self.sample_ids = [sample.sample_id for sample in self.samples]
        self.targets = [sample.label for sample in self.samples]
        self.domains = [sample.domain for sample in self.samples]
        self.client_ids = [sample.client_id for sample in self.samples]
        self.groups = [sample.group for sample in self.samples]
        self.clusters = [sample.cluster or sample.sample_id for sample in self.samples]
        self.metadata = [sample.metadata for sample in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = ImagePreprocessing.load_rgb(sample.path)
        return self.transform(image), sample.label


@dataclass(frozen=True)
class FitImage:
    size: int

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageOps.pad(image, (self.size, self.size), method=Image.Resampling.BILINEAR)


class LocalImageSplitLoader(DatasetLoader):
    """Build primary and monitoring loaders from named map-style image splits."""

    split_aliases = {"validation": "val"}

    @staticmethod
    def _local_path(root: Path, value: str | Path) -> Path:
        """Resolve a path in loader configuration relative to the dataset root."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else root / path

    @staticmethod
    def _image_relative_path(value: str) -> Path:
        """Keep image names in native annotations relative to their image root."""
        path = Path(value.replace("\\", "/"))
        if not path.parts or path.is_absolute() or path.drive or ".." in path.parts:
            raise ValueError(f"Expected a relative image path, got {value!r}")
        return path

    def _normalize_split(self, name: str) -> str:
        return self.split_aliases.get(name, name)

    def set_splits(
        self, args: DatasetLoaderArgs, samples: dict[str, list[LocalImageSample]], classes: list[str], *,
        default_monitor: str = "val", default_final: str = "test", keep_aspect: bool = False,
    ) -> None:
        image_size = int(args.get("image_size", 224))
        if image_size <= 0:
            raise ValueError("data_loader.image_size must be positive")
        if keep_aspect:
            geometry = [FitImage(image_size)]
        else:
            resize_size = int(args.get("resize_size", round(image_size * 256 / 224)))
            if resize_size < image_size:
                raise ValueError("data_loader.resize_size must be at least image_size")
            geometry = ImagePreprocessing.resize_and_crop(resize_size, image_size)
        default_transform = transforms.Compose([
            *geometry, transforms.ToTensor(),
            transforms.Normalize(ImagePreprocessing.IMAGENET_MEAN, ImagePreprocessing.IMAGENET_STD),
        ])
        test_transform = getattr(args, "test_transform", None) or args.get("test_transform") or default_transform
        train_transform = args.transform or args.get("transform") or default_transform

        final = default_final if samples.get(default_final) else default_monitor
        monitor = self._normalize_split(args.get("test_split") or (default_monitor if samples.get(default_monitor) else final))
        selected = self._normalize_split(args.split or ("train" if args.is_train else final))
        for name in (monitor, selected):
            if name not in samples or not samples[name]:
                raise ValueError(f"Unavailable or empty split {name!r}; available splits: {', '.join(samples)}")
        training = args.is_train and selected == "train"
        self.datasets = {
            name: LocalImageDataset(rows, classes, name, train_transform if name == "train" and training else test_transform)
            for name, rows in samples.items()
        }
        self._dataset = self.datasets[selected]
        self._test_dataset = self.datasets[monitor]
        self.final_dataset = self.datasets.get(final, self._test_dataset)
        self._dataset_type = args.dataset_type
        self.num_classes = len(classes)
        self.task_type = "cv"
        self.data_sample_num = len(self._dataset)
        self._data_loader = self.create_loader(
            self._dataset, batch_size=args.batch_size, num_workers=args.num_workers,
            shuffle=training and args.shuffle, generator=self.make_generator(args), pin_memory=args.pin_memory,
        )
        self._test_data_loader = self.create_loader(
            self._test_dataset, batch_size=args.get("test_batch_size") or args.batch_size,
            num_workers=args.num_workers, shuffle=False, pin_memory=args.pin_memory,
        )
