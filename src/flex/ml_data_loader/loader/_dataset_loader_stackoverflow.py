from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ._local_text import LocalTextDataset, LocalTextDatasetLoader, TextRecord
from ..dataset_loader_args import DatasetLoaderArgs


_SPLITS = ("train", "validation", "test")
_SPLIT_ALIASES = {"val": "validation", "dev": "validation"}
_COLUMNS = {
    "post_id": ("id", "postid", "questionid"),
    "user_id": ("owneruserid", "userid", "clientid", "ownerid"),
    "creation_date": ("creationdate", "date", "createdat", "timestamp"),
    "title": ("title",),
    "body": ("body",),
    "tags": ("tags",),
    "post_type": ("posttypeid", "posttype"),
    "split": ("split",),
}
_REQUIRED_COLUMNS = ("post_id", "user_id", "creation_date", "title", "body", "tags")


@dataclass(frozen=True, slots=True)
class _Question:
    post_id: str
    user_id: str
    created: datetime
    text: str
    tags: tuple[str, ...]
    split: str = ""


class DatasetLoader_StackOverflow(LocalTextDatasetLoader):
    """Load a local CSV of whole questions for multi-label Stack Overflow tag prediction.

    The owner is the client and the post ID identifies the sample. A prepared ``split``
    column overrides chronological splitting. Tag vocabulary is always built from train.
    """

    dataset_name = "stackoverflow"

    @staticmethod
    def _csv_columns(fieldnames: list[str]) -> dict[str, str]:
        names = {}
        for name in fieldnames:
            key = re.sub(r"[^a-z0-9]", "", name.lower())
            if key in names:
                raise ValueError(f"Duplicate Stack Overflow CSV header: {name!r}")
            names[key] = name
        fields = {}
        for key, aliases in _COLUMNS.items():
            matched = [names[alias] for alias in aliases if alias in names]
            if len(matched) > 1:
                raise ValueError(f"Ambiguous Stack Overflow CSV columns for {key}: {matched}")
            if matched:
                fields[key] = matched[0]
        missing = [key for key in _REQUIRED_COLUMNS if key not in fields]
        if missing:
            raise ValueError(f"Stack Overflow posts CSV is missing columns: {', '.join(missing)}")
        return fields

    @staticmethod
    def _parse_tags(value: str) -> tuple[str, ...]:
        if value.startswith("["):
            tags = json.loads(value)
            if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
                raise ValueError("Tags must be a JSON list of strings")
        elif value.startswith("<"):
            if not re.fullmatch(r"(?:<[^<>]+>)+", value):
                raise ValueError(f"Malformed Stack Overflow Tags field: {value!r}")
            tags = re.findall(r"<([^<>]+)>", value)
        else:
            tags = re.split(r"[\s|,]+", value)
        return tuple(dict.fromkeys(tag.strip().lower() for tag in tags if tag.strip()))

    @staticmethod
    def _parse_creation_date(value: str) -> datetime:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        created = datetime.fromisoformat(value)
        if created.tzinfo is None:
            return created.replace(tzinfo=timezone.utc)
        return created.astimezone(timezone.utc)

    def _load_questions(self, path: Path) -> tuple[list[_Question], dict[str, int]]:
        questions = []
        seen = set()
        counts = Counter(rows=0, non_questions=0, missing_user=0, missing_text=0, missing_tags=0)
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source, strict=True)
            fields = self._csv_columns(rows.fieldnames or [])
            for row in rows:
                counts["rows"] += 1
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{path}:{rows.line_num} does not match the CSV header")
                values = {key: row[name].strip() for key, name in fields.items()}
                post_type = values.get("post_type", "")
                if post_type and post_type.lower() not in ("1", "question"):
                    counts["non_questions"] += 1
                    continue
                if not values["user_id"]:
                    counts["missing_user"] += 1
                    continue
                text = "\n".join(part for part in (values["title"], values["body"]) if part)
                if not text:
                    counts["missing_text"] += 1
                    continue
                try:
                    tags = self._parse_tags(values["tags"])
                    if not tags:
                        counts["missing_tags"] += 1
                        continue
                    post_id = values["post_id"]
                    if not post_id or post_id in seen:
                        raise ValueError(f"Missing or duplicated Stack Overflow post ID: {post_id!r}")
                    created = self._parse_creation_date(values["creation_date"])
                    split = values.get("split", "").lower()
                    split = _SPLIT_ALIASES.get(split, split)
                    if split and split not in _SPLITS:
                        raise ValueError(f"Unknown Stack Overflow split: {split!r}")
                except ValueError as exc:
                    raise ValueError(f"{path}:{rows.line_num}: {exc}") from exc
                seen.add(post_id)
                questions.append(_Question(post_id, values["user_id"], created, text, tags, split))
        counts["questions"] = len(questions)
        return questions, dict(counts)

    @staticmethod
    def _split_questions(questions: list[_Question], train_fraction: float, validation_fraction: float):
        questions.sort(key=lambda question: (question.created, question.post_id))
        if any(question.split for question in questions):
            if not all(question.split for question in questions):
                raise ValueError("Set a split on every Stack Overflow question when providing prepared splits")
            splits = {name: [] for name in _SPLITS}
            for question in questions:
                splits[question.split].append(question)
            if not splits["train"] or not splits["test"]:
                raise ValueError("Prepared Stack Overflow splits require at least one train and one test question")
            return splits

        size = len(questions)
        if size < 3:
            raise ValueError("Chronological Stack Overflow splits require at least three questions")
        if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 - train_fraction):
            raise ValueError("Stack Overflow train_fraction and validation_fraction must leave room for test")
        train_end = min(max(1, int(size * train_fraction)), size - 2)
        validation_end = train_end + min(max(1, int(size * validation_fraction)), size - train_end - 1)
        return {
            "train": questions[:train_end],
            "validation": questions[train_end:validation_end],
            "test": questions[validation_end:],
        }

    def _create_inner(self, args: DatasetLoaderArgs) -> None:
        root = Path(args.root)
        source = root if root.is_file() else root / (args.get("source_file") or "posts.csv")
        if not source.is_file():
            raise FileNotFoundError(f"Stack Overflow posts CSV not found: {source}. Provide a local prepared source.")

        questions, self.source_counts = self._load_questions(source)
        splits = self._split_questions(questions, float(args.get("train_fraction", 0.8)),
                                       float(args.get("validation_fraction", 0.1)))
        max_tags = int(args.get("max_tags", 500))
        if max_tags < 1:
            raise ValueError("Stack Overflow max_tags must be positive")
        train_counts = Counter(tag for question in splits["train"] for tag in question.tags)
        classes = sorted(train_counts, key=lambda tag: (-train_counts[tag], tag))[:max_tags]
        tag_to_idx = {tag: i for i, tag in enumerate(classes)}

        datasets = {}
        self.label_coverage = {}
        self.label_distributions = {}
        for split, posts in splits.items():
            records = []
            distribution = Counter()
            for post in posts:
                labels = tuple(sorted(tag_to_idx[tag] for tag in post.tags if tag in tag_to_idx))
                distribution.update(labels)
                records.append(TextRecord(
                    text=post.text, label=labels, sample_id=post.post_id,
                    client_id=post.user_id, cluster_id=post.post_id,
                    metadata={"creation_date": post.created.isoformat(), "native_tags": post.tags},
                ))
            dataset = LocalTextDataset(records, classes, split=split, sparse_multilabel=True)
            dataset.user_ids = dataset.client_ids
            dataset.dates = [record.metadata["creation_date"] for record in records]
            datasets[split] = dataset
            self.label_distributions[split] = dict(distribution)
            self.label_coverage[split] = {
                "questions": len(posts),
                "with_known_tag": sum(bool(record.label) for record in records),
                "total_tags": sum(len(post.tags) for post in posts),
                "known_tags": sum(len(record.label) for record in records),
            }

        self.source_path = str(source.resolve())
        self.tag_to_idx = tag_to_idx
        self.num_classes = len(classes)
        self.train_label_distribution = self.label_distributions["train"]
        self.test_label_distribution = self.label_distributions["test"]
        self._set_text_datasets(args, datasets, default_eval="test", split_aliases=_SPLIT_ALIASES, multilabel=True)
