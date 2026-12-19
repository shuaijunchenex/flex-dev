from __future__ import annotations

import csv
from itertools import zip_longest
from pathlib import Path

from ..dataset_loader_args import DatasetLoaderArgs
from ._local_text import LocalTextDataset, LocalTextDatasetLoader, TextRecord


class DatasetLoader_AmazonWILDS(LocalTextDatasetLoader):
    """Amazon review stars with official WILDS ID/OOD splits and reviewer clients."""

    _SPLITS = {0: "train", 1: "val", 2: "id_val", 3: "test", 4: "id_test"}
    _CLASSES = ("1", "2", "3", "4", "5")
    _SPLIT_ALIASES = {
        "val_ood": "val", "ood_val": "val", "validation": "val", "val_id": "id_val",
        "test_ood": "test", "ood_test": "test", "test_id": "id_test",
    }

    def _create_inner(self, args: DatasetLoaderArgs) -> None:
        self._set_text_datasets(
            args, self._load_splits(Path(args.root)), default_eval="val", split_aliases=self._SPLIT_ALIASES,
        )

    @staticmethod
    def _data_dir(root: Path) -> Path:
        if (root / "reviews.csv").is_file():
            return root
        candidates = sorted(path for path in root.glob("amazon_v*") if (path / "reviews.csv").is_file())
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise ValueError(f"Multiple local Amazon-WILDS versions in {root}. Set root to one version directory.")
        raise FileNotFoundError(f"Missing Amazon-WILDS reviews.csv under {root}. Extract the official archive first.")

    def _load_splits(self, root: Path) -> dict[str, LocalTextDataset]:
        directory = self._data_dir(root)
        reviews_path = directory / "reviews.csv"
        splits_path = directory / "splits" / "user.csv"
        by_split: dict[str, list[TextRecord]] = {name: [] for name in self._SPLITS.values()}

        with (
            reviews_path.open(encoding="utf-8-sig", newline="") as review_file,
            splits_path.open(encoding="utf-8-sig", newline="") as split_file,
        ):
            reviews, membership = csv.DictReader(review_file), csv.DictReader(split_file)
            if not {"reviewerID", "reviewText", "overall"} <= set(reviews.fieldnames or ()):
                raise ValueError(f"Expected reviewerID, reviewText and overall columns in {reviews_path}.")
            if "split" not in (membership.fieldnames or ()):
                raise ValueError(f"Expected split column in {splits_path}.")

            # The official user.csv is indexed by position before excluding split -1.
            for index, (review, split) in enumerate(zip_longest(reviews, membership)):
                if review is None or split is None:
                    raise ValueError(f"{reviews_path} and {splits_path} have different row counts (row {index}).")
                try:
                    code = int(split["split"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid WILDS split code on row {index} of {splits_path}.") from exc
                if code == -1:
                    continue
                if code not in self._SPLITS:
                    raise ValueError(f"Unknown WILDS split code {code} on row {index} of {splits_path}.")

                reviewer, text = review["reviewerID"], review["reviewText"]
                if not reviewer or text is None:
                    raise ValueError(f"Missing reviewer ID or review text on row {index} of {reviews_path}.")
                try:
                    stars = float(review["overall"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid star rating on row {index} of {reviews_path}.") from exc
                if not stars.is_integer() or not 1 <= stars <= 5:
                    raise ValueError(f"Star rating must be 1–5 on row {index} of {reviews_path}, got {stars!r}.")

                by_split[self._SPLITS[code]].append(TextRecord(
                    text=text, label=int(stars) - 1, sample_id=str(index), client_id=reviewer, cluster_id=reviewer,
                    metadata={
                        "reviewer_id": reviewer, "product_id": review.get("asin"), "category": review.get("category"),
                        "review_year": review.get("reviewYear"), "review_time": review.get("reviewTime"),
                        "unix_review_time": review.get("unixReviewTime"), "stars": int(stars), "source_row": index,
                    },
                ))

        return {split: LocalTextDataset(rows, self._CLASSES, split=split) for split, rows in by_split.items()}
