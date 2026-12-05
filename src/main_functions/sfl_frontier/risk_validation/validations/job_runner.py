from __future__ import annotations

import copy
import time

import torch

from flex.ml_models.nn_model_factory import NNModelFactory
from flex.ml_utils import console
from flex.sfl.codec import ImageCodec
from flex.sfl.compression import CutCompressorFactory
from flex.sfl.trainer import SflTrainerFactory

from .dataset_builder import DatasetBuilder
from .run_store import RunStore


class JobRunner:
    """
    " Resolve a job into the full set of sections it uses, run it once, and store the record.

    A job names a family (F frozen features, R raw images, T trainable front, REF uncompressed raw
    images as the reference estimator), an operating point, a condition, a seed, a learning rate
    and an estimator role (deployed, group, pooled_target, pooled_erm).
    """

    TRAINER_TYPE = {"F": "frozen_cached", "R": "raw_image", "REF": "raw_image", "T": "split_round"}
    ROLES = {"deployed": ("plain", "none", None), "group": ("group_conditional", "target", "within_group"),
             "pooled_target": ("plain", "target", "pooled"), "pooled_erm": ("plain", "none", None)}

    def __init__(self, builders: dict[str, DatasetBuilder], store: RunStore, sections: dict, device: str):
        self.builders, self.store, self.sections, self.device = builders, store, sections, device
        return

    @staticmethod
    def parse_feature_op(op: str) -> dict:
        """
        " ``E3-b8``, ``E3-b4-p`` (pooled), ``E5-fp16`` (unquantized), ``E5-b8-v4`` (4 augmented views per sample)
        """
        parts = op.split("-")
        flags = parts[2:]
        return dict(entry=parts[0], bits=None if parts[1] == "fp16" else int(parts[1][1:]), pool="p" in flags,
                    views=next((int(f[1:]) for f in flags if f.startswith("v")), 0))

    @staticmethod
    def parse_image_op(op: str) -> dict:
        codec, res, quality = op.split("-")
        return dict(codec=codec, res=int(res[1:]), quality=int(quality[1:]))

    def resolve(self, job: dict) -> dict:
        family = job["family"]
        head, weighting_mode, weighting = self.ROLES[job.get("role", "deployed")]
        trainer = copy.deepcopy(self.sections.get("sfl_trainer", {}))
        trainer.update(copy.deepcopy(self.sections.get("sfl_trainer_families", {}).get(family, {})))
        trainer.update(copy.deepcopy(job.get("trainer", {})))
        trainer["optimizer"] = dict(trainer.get("optimizer", {"type": "adamw", "weight_decay": 1e-4}), lr=float(job["lr"]))
        trainer.update(trainer_type=self.TRAINER_TYPE[family], seed=int(job["seed"]), device=self.device,
                       head=head, sample_weighting=weighting_mode)
        model = copy.deepcopy(self.sections.get("nn_model", {}))
        if family == "F":
            model["cut_entry"] = self.parse_feature_op(job["op"])["entry"]
        elif family == "T":
            model["cut_entry"] = model.get("t_cut_entry", "E3")
        model.pop("t_cut_entry", None)
        model["num_classes"] = self.builders[job["dataset"]].num_classes
        resolved = dict(job=dict(job), dataset=self.builders[job["dataset"]].cfg, nn_model=model, sfl_trainer=trainer,
                        weighting=weighting)
        if family == "T":
            resolved["cut_compression"] = dict(job.get("compression", {"method": "none"}), seed=int(job["seed"]))
        return resolved

    def execute(self, resolved: dict) -> dict:
        job = resolved["job"]
        family, builder = job["family"], self.builders[job["dataset"]]
        start = time.time()
        feature_op = self.parse_feature_op(job["op"]) if family == "F" else None
        data = builder.bundle(job["condition"], images=family != "F",
                              features_entry=feature_op["entry"] if feature_op else None,
                              feature_views=feature_op["views"] if feature_op else 0,
                              target=job.get("target", "source"), weighting=resolved["weighting"])
        # The model's random initialization (at least the new head) must not depend on earlier runs.
        torch.manual_seed(int(job["seed"]))
        model = NNModelFactory.create(NNModelFactory.create_args(resolved["nn_model"]))
        trainer = SflTrainerFactory.create(SflTrainerFactory.create_args({"sfl_trainer": resolved["sfl_trainer"]}))
        trainer.set_model(model).set_data(data)
        if family == "F" and feature_op["bits"] is not None:
            trainer.set_feature_codec(builder.feature_codec(feature_op["entry"], feature_op["bits"], feature_op["pool"]))
        if family == "R":
            trainer.set_image_codec(ImageCodec(**self.parse_image_op(job["op"])))
        if family == "T":
            trainer.set_compressor(CutCompressorFactory.create_compressor(
                CutCompressorFactory.create_args({"cut_compression": resolved["cut_compression"]})))
        record = trainer.train().to_dict()
        record["extra"].update(job=job, wall_seconds=time.time() - start)
        return record

    def run(self, job: dict) -> dict:
        name = job["name"]
        if self.store.done(name):
            return self.store.load(name)
        console.out(f"[run] {name}")
        resolved = self.resolve(job)
        record = self.execute(resolved)
        self.store.save(name, resolved, record)
        return record

    @staticmethod
    def best_checkpoint(record: dict, key: str = "val_ce") -> dict:
        """
        " The checkpoint with the lowest validation CE (or the highest validation accuracy)
        """
        if key == "val_acc":
            return max(record["checkpoints"], key=lambda c: (c["val_acc"], -c["epoch"]))
        return min(record["checkpoints"], key=lambda c: (c[key], c["epoch"]))
