from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial

import torch
from torch.utils.data import Dataset

from ..dataset_loader import DatasetLoader
from ..dataset_loader_args import DatasetLoaderArgs
from ..dataset_loader_util import DatasetLoaderUtil


@dataclass(frozen=True, slots=True)
class TextRecord:
    text: str
    label: int | tuple[float, ...] | tuple[int, ...]
    sample_id: str
    client_id: str
    cluster_id: str
    group_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


class LocalTextDataset(Dataset):
    """Raw (label, text) pairs and row-aligned metadata from one official split."""

    def __init__(self, records: Iterable[TextRecord], classes: Sequence[str], *,
                 split: str, sparse_multilabel: bool = False):
        self._records = list(records)
        self.classes = list(classes)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.split = split
        self._sparse_multilabel = sparse_multilabel

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> tuple[int | tuple[float, ...], str]:
        record = self._records[index]
        return self._target(record), record.text

    def _target(self, record: TextRecord) -> int | tuple[float, ...]:
        if not self._sparse_multilabel:
            return record.label
        target = [0.0] * len(self.classes)
        for label_id in record.label:
            target[label_id] = 1.0
        return tuple(target)

    @property
    def targets(self) -> list[int | tuple[float, ...]]:
        return [self._target(row) for row in self._records]

    @property
    def sample_ids(self) -> list[str]:
        return [row.sample_id for row in self._records]

    @property
    def client_ids(self) -> list[str]:
        return [row.client_id for row in self._records]

    @property
    def groups(self) -> list[str]:
        return [row.client_id if row.group_id is None else row.group_id for row in self._records]

    @property
    def clusters(self) -> list[str]:
        return [row.cluster_id for row in self._records]

    @property
    def metadata(self) -> list[dict[str, object]]:
        return [
            dict(row.metadata, sample_id=row.sample_id, client_id=row.client_id,
                 cluster_id=row.cluster_id, group_id=row.client_id if row.group_id is None else row.group_id,
                 split=self.split)
            for row in self._records
        ]


class LocalTextDatasetLoader(DatasetLoader):
    """Wire a collection of local official splits into the Flex loader contract."""

    @staticmethod
    def _collate_local_text(batch, *, hf_tokenizer, max_len: int, multilabel: bool):
        if not multilabel:
            return DatasetLoaderUtil.text_collate_fn_hf(
                batch, hf_tokenizer=hf_tokenizer, max_len=max_len, tuple_format="label_text",
            )

        # Reuse the standard tokenizer path without coercing multi-hot vectors to scalar IDs.
        encodings, _ = DatasetLoaderUtil.text_collate_fn_hf(
            [(0, text) for _, text in batch],
            hf_tokenizer=hf_tokenizer, max_len=max_len, tuple_format="label_text",
        )
        return encodings, torch.tensor([target for target, _ in batch], dtype=torch.float32)

    def _get_split(self, name: str, aliases: Mapping[str, str]) -> LocalTextDataset:
        key = aliases.get(name, name)
        if key not in self.datasets:
            raise ValueError(
                f"Unknown {self.dataset_type} split {name!r}. Expected one of {', '.join(self.datasets)}."
            )
        return self.datasets[key]

    def _set_text_datasets(self, args: DatasetLoaderArgs, datasets: Mapping[str, LocalTextDataset], *,
                           default_eval: str, split_aliases: Mapping[str, str] | None = None,
                           multilabel: bool = False) -> None:
        aliases = split_aliases or {}

        self.datasets = dict(datasets)
        self._dataset_type = args.dataset_type
        requested = args.split or ("train" if args.is_train else "test")
        self._dataset = self._get_split(requested, aliases)
        self._test_dataset = self._get_split(args.get("test_split") or default_eval, aliases)
        self.final_dataset = self.datasets["test"]
        self.tokenizer = getattr(args, "tokenizer", None)
        if self.tokenizer is not None:
            args.vocab_size = getattr(self.tokenizer, "vocab_size", args.vocab_size)
        self.task_type = "nlp"
        self.data_sample_num = len(self._dataset)
        self.num_classes = len(self._dataset.classes)
        self.label_format = "multilabel" if multilabel else "multiclass"

        collate = partial(
            self._collate_local_text, hf_tokenizer=self.tokenizer, max_len=args.max_len, multilabel=multilabel,
        )
        shuffle = args.shuffle and args.is_train and self._dataset.split == "train" and len(self._dataset) > 0
        self._data_loader = self.create_loader(
            self._dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers, collate_fn=collate,
            pin_memory=args.pin_memory, generator=self.make_generator(args),
        )
        self._test_data_loader = self.create_loader(
            self._test_dataset, batch_size=args.get("test_batch_size", None) or args.batch_size,
            shuffle=False, num_workers=args.num_workers, collate_fn=collate, pin_memory=args.pin_memory,
        )

    def get_dataset(self) -> LocalTextDataset:
        return self.data_loader.dataset
