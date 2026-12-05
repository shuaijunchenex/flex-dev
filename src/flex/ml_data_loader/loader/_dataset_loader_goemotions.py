from __future__ import annotations

from collections.abc import Iterable
import csv
from pathlib import Path

from ..dataset_loader_args import DatasetLoaderArgs
from ._local_text import LocalTextDataset, LocalTextDatasetLoader, TextRecord


class DatasetLoader_GoEmotions(LocalTextDatasetLoader):
    """Official GoEmotions consensus labels with subreddit clients and thread clusters."""

    _SPLITS = ("train", "dev", "test")
    _SPLIT_ALIASES = {"val": "dev", "validation": "dev"}

    def _create_inner(self, args: DatasetLoaderArgs) -> None:
        self._set_text_datasets(
            args, self._load_splits(Path(args.root)), default_eval="dev", split_aliases=self._SPLIT_ALIASES, multilabel=True,
        )

    def _official_data_dir(self, root: Path) -> Path:
        for directory in (root, root / "data"):
            if all((directory / f"{split}.tsv").is_file() for split in self._SPLITS):
                return directory
        raise FileNotFoundError(f"Expected official GoEmotions train.tsv, dev.tsv and test.tsv in {root} or {root / 'data'}.")

    def _read_splits(self, directory: Path, class_count: int) -> dict[str, list[tuple[str, tuple[int, ...], str]]]:
        records = {}
        comment_ids = set()
        for split in self._SPLITS:
            rows = []
            path = directory / f"{split}.tsv"
            with path.open(encoding="utf-8-sig", newline="") as source:
                for line, row in enumerate(csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE), start=1):
                    if len(row) != 3:
                        raise ValueError(f"{path}:{line} needs text, comma-separated emotion IDs and a comment ID.")
                    text, labels, comment_id = row
                    if not comment_id or comment_id in comment_ids:
                        raise ValueError(f"{path}:{line} has a missing or duplicate comment ID {comment_id!r}.")
                    try:
                        label_ids = tuple(sorted(set(int(label) for label in labels.split(","))))
                    except ValueError as exc:
                        raise ValueError(f"{path}:{line} has invalid emotion IDs {labels!r}.") from exc
                    if any(not 0 <= label < class_count for label in label_ids):
                        raise ValueError(f"{path}:{line} has emotion IDs outside [0, {class_count}).")
                    comment_ids.add(comment_id)
                    rows.append((text, label_ids, comment_id))
            records[split] = rows
        return records

    @staticmethod
    def _read_metadata(directories: Iterable[Path], comment_ids: set[str]) -> dict[str, tuple[str, str]]:
        shards = set()
        for directory in directories:
            shards.update(directory.glob("goemotions_[0-9]*.csv"))
        if not shards:
            raise FileNotFoundError("Missing GoEmotions raw goemotions_*.csv shards for subreddit/thread metadata.")

        metadata = {}
        for path in sorted(shards):
            with path.open(encoding="utf-8-sig", newline="") as source:
                rows = csv.DictReader(source)
                if not {"id", "subreddit", "link_id"} <= set(rows.fieldnames or ()):
                    raise ValueError(f"Expected id, subreddit and link_id columns in {path}.")
                for row in rows:
                    comment_id = row["id"]
                    if comment_id not in comment_ids:
                        continue
                    context = (row["subreddit"], row["link_id"])
                    if not all(context):
                        raise ValueError(f"Missing subreddit or thread for GoEmotions comment {comment_id!r} in {path}.")
                    if metadata.setdefault(comment_id, context) != context:
                        raise ValueError(f"Conflicting subreddit/thread metadata for GoEmotions comment {comment_id!r}.")

        missing = comment_ids.difference(metadata)
        if missing:
            raise ValueError(f"GoEmotions raw metadata is missing {len(missing)} official comments (e.g. {min(missing)!r}).")
        return metadata

    def _load_splits(self, root: Path) -> dict[str, LocalTextDataset]:
        directory = self._official_data_dir(root)
        vocabulary = directory / "emotions.txt"
        classes = [line.strip() for line in vocabulary.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not classes or len(set(classes)) != len(classes):
            raise ValueError(f"Expected non-empty, unique emotion names in {vocabulary}.")

        splits = self._read_splits(directory, len(classes))
        metadata = self._read_metadata(
            {directory, directory / "full_dataset", root, root / "full_dataset"},
            {comment_id for rows in splits.values() for _, _, comment_id in rows},
        )
        datasets = {}
        for split, rows in splits.items():
            records = []
            for text, labels, comment_id in rows:
                subreddit, thread_id = metadata[comment_id]
                records.append(TextRecord(
                    text=text, label=labels, sample_id=comment_id, client_id=subreddit, cluster_id=thread_id,
                    metadata={"subreddit": subreddit, "thread_id": thread_id, "link_id": thread_id},
                ))
            datasets[split] = LocalTextDataset(records, classes, split=split, sparse_multilabel=True)
        return datasets
