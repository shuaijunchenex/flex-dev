from __future__ import annotations

from ..dataset_loader import DatasetLoader
from ..dataset_loader_args import DatasetLoaderArgs

import torchvision.transforms as transforms
import torchvision.datasets as datasets

# Standard CIFAR-100 normalization values
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

'''
Dataset loader for Cifar100
'''
class DatasetLoader_Cifar100(DatasetLoader):
    def __init__(self):
        super().__init__()

    @staticmethod
    def _transforms(preset: str):
        """none (default, no augmentation) | standard32 (pad-4 crop + flip at 32x32)."""
        plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)])
        if preset == "none":
            return plain, plain
        if preset == "standard32":
            return transforms.Compose([
                transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                transforms.ToTensor(), transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]), plain
        raise ValueError(f"Unknown CIFAR-100 train_augmentation {preset!r}")

    #override
    def _create_inner(self, args: DatasetLoaderArgs) -> None:
        train_default, test_default = self._transforms(args.get("train_augmentation", "none"))
        if args.transform is None:
            args.transform = train_default
        else:
            # A caller-supplied transform keeps serving both splits, as before.
            test_default = args.transform

        self.data_sample_num = 50000
        self.task_type = "cv"

        self._dataset = datasets.CIFAR100(root=args.root, train=args.is_train, transform=args.transform, download=args.is_download)
        generator = self.make_generator(args)
        self._data_loader = DatasetLoader.create_loader(self._dataset, batch_size=args.batch_size, shuffle=args.shuffle, num_workers=args.num_workers, generator=generator)

        test_transform = getattr(args, "test_transform", None) or test_default
        test_batch_size = getattr(args, "test_batch_size", None) or args.batch_size

        self._test_dataset = datasets.CIFAR100(root=args.root, train=False, transform=test_transform, download=args.is_download)
        self._test_data_loader = DatasetLoader.create_loader(self._test_dataset, batch_size=test_batch_size, shuffle=False, num_workers=args.num_workers)
        return
