"""Factory and format regressions for the local frontier benchmark loaders."""
from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from flex.ml_data_loader import DatasetLoaderFactory


class _Tokenizer:
    vocab_size = 128
    model_input_names = ["input_ids", "attention_mask"]

    def __call__(self, texts, **kwargs):
        assert kwargs["return_tensors"] == "pt"
        ids = torch.tensor([[1, len(text) % 126 + 2] for text in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class TestFrontierDatasets:
    @staticmethod
    def _loader(root, name, **options):
        config = dict(name=name, root=str(root), is_download=False, num_workers=0, batch_size=8,
                      shuffle=False, generator_seed=11)
        config.update(options)
        args = DatasetLoaderFactory.create_args({"data_loader": config})
        args.tokenizer = _Tokenizer()
        callback = []
        loader = DatasetLoaderFactory.create(args, callback.append)
        assert callback == [loader]
        assert loader.is_loaded
        assert loader.dataset_type == name
        assert loader.data_sample_num == len(loader.data_set)
        return loader

    @staticmethod
    def _image(path, value=128):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 10), (value, 64, 32)).save(path)

    @staticmethod
    def _csv(path, fields, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            writer.writerows(rows)

    @staticmethod
    def _check_metadata(dataset):
        assert len(set(dataset.sample_ids)) == len(dataset)
        assert len(dataset.client_ids) == len(dataset.groups) == len(dataset.clusters) == len(dataset)
        assert len(dataset.targets) == len(dataset)

    def _check_image_batch(self, loader):
        images, labels = next(iter(loader.data_loader))
        assert images.ndim == 4 and images.shape[1] == 3
        assert labels.ndim == 1 and labels.dtype == torch.long
        self._check_metadata(loader.data_set)

    def _check_text_batch(self, loader, *, multilabel=False):
        encoded, labels = next(iter(loader.data_loader))
        assert encoded["input_ids"].shape == encoded["attention_mask"].shape
        assert labels.ndim == (2 if multilabel else 1)
        assert labels.dtype == (torch.float32 if multilabel else torch.long)
        self._check_metadata(loader.data_set)
        return labels

    def test_office_home_factory_and_stratified_splits(self, tmp_path):
        for domain in ("Art", "Clipart", "Product", "Real World"):
            for label in ("Bike", "Mug"):
                for index in range(5):
                    self._image(tmp_path / domain / label / f"{index}.jpg")

        loader = self._loader(tmp_path, "office_home")
        self._check_image_batch(loader)
        train_ids = set(loader.data_set.sample_ids)
        monitor_ids = set(loader.test_data_loader.dataset.sample_ids)
        final_ids = set(loader.final_dataset.sample_ids)
        assert train_ids.isdisjoint(monitor_ids | final_ids)
        assert monitor_ids.isdisjoint(final_ids)
        assert len(train_ids | monitor_ids | final_ids) == 40
        assert set(loader.data_set.classes) == {"Bike", "Mug"}
        assert self._loader(tmp_path, "office_home").data_set.sample_ids == loader.data_set.sample_ids
        test_loader = self._loader(tmp_path, "office_home", is_train=False)
        assert set(test_loader.data_set.sample_ids) == final_ids
        assert set(test_loader.test_data_loader.dataset.sample_ids) == monitor_ids

    def _cct_fixture(self, root, *, shared_sequence=False):
        for index, (split, location, sequence) in enumerate([
            ("train", 1, "seen-a"), ("cis_val", 1, "seen-a" if shared_sequence else "seen-b"),
            ("cis_test", 1, "seen-c"), ("trans_val", 2, "unseen-a"), ("trans_test", 3, "unseen-b"),
        ], start=1):
            filename = f"{index}.jpg"
            self._image(root / "images" / filename)
            rows = {
                "images": [{"id": str(index), "file_name": filename, "location": location, "seq_id": sequence}],
                "annotations": [{"id": str(index), "image_id": str(index), "category_id": 1}],
                "categories": [{"id": 0, "name": "empty"}, {"id": 1, "name": "raccoon"}],
            }
            if split == "train":
                self._image(root / "images" / "retained.jpg")
                rows["images"].append({"id": "retained", "file_name": "retained.jpg",
                                       "location": location, "seq_id": "train-only"})
                rows["annotations"].append({"id": "retained", "image_id": "retained", "category_id": 1})
            (root / f"{split}_annotations.json").write_text(json.dumps(rows), encoding="utf-8")

    def test_cct20_preserves_official_camera_cohorts(self, tmp_path):
        self._cct_fixture(tmp_path)
        loader = self._loader(tmp_path, "cct20")
        self._check_image_batch(loader)
        assert {"train", "cis_val", "cis_test", "trans_val", "trans_test"} <= loader.datasets.keys()
        assert set(loader.datasets["train"].client_ids) == set(loader.datasets["cis_test"].client_ids)
        assert set(loader.datasets["train"].client_ids).isdisjoint(loader.datasets["trans_test"].client_ids)
        trans = self._loader(tmp_path, "cct20", split="trans_test", is_train=False)
        assert trans.data_set.sample_ids == loader.datasets["trans_test"].sample_ids

    def test_cct20_sequence_safe_split_keeps_evaluation_frames(self, tmp_path):
        self._cct_fixture(tmp_path, shared_sequence=True)
        official = self._loader(tmp_path, "cct20", sequence_policy="official")
        safe = self._loader(tmp_path, "cct20", sequence_policy="sequence_safe")
        assert len(official.data_set) == 2
        assert len(safe.data_set) == 1
        assert set(safe.data_set.clusters).isdisjoint(safe.datasets["cis_val"].clusters)
        assert safe.datasets["cis_val"].sample_ids == official.datasets["cis_val"].sample_ids

    def test_exdark_preserves_official_folds_and_lighting(self, tmp_path):
        annotation = tmp_path / "Groundtruth" / "imageclasslist.txt"
        annotation.parent.mkdir()
        for n in (1, 2, 3):
            self._image(tmp_path / "Bicycle" / f"{n}.png")
        annotation.write_text("Name | Class | Light | In/Out | Train/Val/Test\n"
                              "1.png 1 2 1 1\n2.png 1 3 2 2\n3.png 1 4 2 3\n", encoding="utf-8")
        loader = self._loader(tmp_path, "exdark")
        self._check_image_batch(loader)
        assert "Bicycle" in loader.data_set.classes
        assert [len(part) for part in (loader.data_set, loader.test_data_loader.dataset, loader.final_dataset)] == [1, 1, 1]
        assert loader.data_set.groups != loader.final_dataset.groups
        assert loader.data_set.client_ids == loader.final_dataset.client_ids

    def test_amazon_wilds_keeps_known_and_new_reviewers(self, tmp_path):
        self._csv(tmp_path / "reviews.csv", ["reviewerID", "reviewText", "overall"], [
            ("known", "training review", 5), ("other", "new reviewer validation", 2),
            ("known", "known validation", 3), ("new", "new reviewer test", 1),
            ("known", "known test", 4), ("unused", "outside benchmark", 5),
        ])
        self._csv(tmp_path / "splits" / "user.csv", ["split"], [(0,), (1,), (2,), (3,), (4,), (-1,)])
        loader = self._loader(tmp_path, "amazon_wilds")
        assert self._check_text_batch(loader).tolist() == [4]
        collate = pickle.loads(pickle.dumps(loader.data_loader.collate_fn))
        assert collate([loader.data_set[0]])[1].tolist() == [4]
        assert set(loader.datasets) == {"train", "val", "id_val", "test", "id_test"}
        assert loader.datasets["train"].client_ids == loader.datasets["id_test"].client_ids
        assert loader.datasets["train"].client_ids != loader.datasets["test"].client_ids
        assert list(self._loader(tmp_path, "amazon_wilds", split="test", is_train=False).data_set.targets) == [0]

    def test_goemotions_joins_annotators_by_comment_id(self, tmp_path):
        for name, row in {"train": "sample text\t0,2\ta\n", "dev": "dev text\t1\tb\n",
                          "test": "test text\t2\tc\n"}.items():
            (tmp_path / f"{name}.tsv").write_text(row, encoding="utf-8")
        (tmp_path / "emotions.txt").write_text("admiration\njoy\nneutral\n", encoding="utf-8")
        self._csv(tmp_path / "full_dataset" / "goemotions_1.csv", ["id", "subreddit", "link_id"], [
            ("a", "community_a", "thread_a"), ("a", "community_a", "thread_a"),
            ("b", "community_b", "thread_b"), ("c", "community_c", "thread_c"),
        ])
        loader = self._loader(tmp_path, "goemotions")
        assert self._check_text_batch(loader, multilabel=True).tolist() == [[1, 0, 1]]
        assert list(loader.data_set.sample_ids) == ["a"]
        assert list(loader.data_set.client_ids) == ["community_a"]
        assert list(loader.data_set.clusters) == ["thread_a"]
        assert list(loader.test_data_loader.dataset.sample_ids) == ["b"]

    def test_stackoverflow_tag_vocabulary_uses_train_questions_only(self, tmp_path):
        self._csv(tmp_path / "posts.csv", ["Id", "OwnerUserId", "CreationDate", "Title", "Body", "Tags", "PostTypeId", "split"], [
            (10, 100, "2017-01-01", "one", "question text", "<python><pandas>", 1, "train"),
            (11, 100, "2017-01-02", "two", "question text", "<python>", 1, "train"),
            (12, 101, "2017-01-03", "three", "answer text", "<answer-only>", 2, "train"),
            (13, 100, "2018-01-01", "four", "question text", "<pandas>", 1, "validation"),
            (14, 103, "2019-01-01", "five", "question text", "<new-tag>", 1, "test"),
        ])
        loader = self._loader(tmp_path, "stackoverflow", max_tags=10)
        assert list(loader.data_set.classes) == ["python", "pandas"]
        assert set(loader.data_set.sample_ids) == {"10", "11"}
        assert self._check_text_batch(loader, multilabel=True).tolist() == [[1, 1], [1, 0]]
        test = self._loader(tmp_path, "stackoverflow", split="test", is_train=False, max_tags=10)
        assert self._check_text_batch(test, multilabel=True).tolist() == [[0, 0]]

    @pytest.mark.parametrize("name", ["office_home", "cct20", "exdark", "amazon_wilds", "goemotions", "stackoverflow"])
    def test_example_configs_use_the_standard_loader_section(self, name):
        path = Path(__file__).resolve().parents[1] / "yamls" / "dataset_loader" / f"{name}.yaml"
        args = DatasetLoaderFactory.create_args(yaml.safe_load(path.read_text(encoding="utf-8")))
        assert args.dataset_type == name
        assert not args.is_download
        assert args.get("test_split")
