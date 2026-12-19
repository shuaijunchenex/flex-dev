from __future__ import annotations

import copy
import time

import torch

from flex.ml_models.nn_model_factory import NNModelFactory
from flex.ml_utils import console
from flex.ml_utils.communication.codec import ImageCodec
from flex.sfl.compression import CutCompressorFactory
from flex.sfl.trainer import SflTrainerFactory

from .dataset_builder import DatasetBuilder
from .run_store import RunStore


class JobRunner:
    """
    " Resolve a job into the full set of sections it uses, run it once, and store the record.

    A job names a family (frozen_features, raw_images, trainable_front, split_lora, local_loss, or
    reference_images: uncompressed raw images as the reference estimator), an operating point, a condition,
    a seed, a learning rate and an estimator role (deployed, group, pooled_target, pooled_erm). Federated
    learning is not run here: its baseline runs with the federated framework and is read by
    ``FederatedResults``.
    """

    TRAINER_TYPE = {"frozen_features": "frozen_cached", "raw_images": "raw_image", "reference_images": "raw_image",
                    "trainable_front": "split_round", "split_lora": "split_round", "local_loss": "split_local"}
    # Families that train a front on the device and send cut activations
    SPLIT_FAMILIES = ("trainable_front", "split_lora", "local_loss")
    # Keys of a front-training variant that configure the model or trainer rather than the cut compressor
    SPLIT_VARIANT_KEYS = ("cut", "rank", "rear", "alpha", "aux_hidden")
    ROLES = {"deployed": ("plain", "none", None), "group": ("group_conditional", "target", "within_group"),
             "pooled_target": ("plain", "target", "pooled"), "pooled_erm": ("plain", "none", None)}

    def __init__(self, builders: dict[str, DatasetBuilder], store: RunStore, sections: dict, device: str):
        self.builders, self.store, self.sections, self.device = builders, store, sections, device
        return

    @staticmethod
    def parse_feature_op(op: str) -> dict:
        """
        " ``E3-b8``, ``E3-b4-p`` (pooled), ``E5-fp16`` (unquantized); ``E5-b8-m4`` uploads the image's features and
        " 3 augmented views per training sample, ``E5-b8-v4`` (superseded) 4 augmented views without the image itself
        """
        parts = op.split("-")
        flags = parts[2:]
        views = next(((int(f[1:]), f[0] == "m") for f in flags if f[:1] in ("m", "v") and f[1:].isdigit()), (0, False))
        return dict(entry=parts[0], bits=None if parts[1] == "fp16" else int(parts[1][1:]), pool="p" in flags,
                    views=views[0], views_with_original=views[1])

    @staticmethod
    def parse_image_op(op: str) -> dict:
        codec, res, quality = op.split("-")
        return dict(codec=codec, res=int(res[1:]), quality=int(quality[1:]))

    @staticmethod
    def parse_federated_op(op: str) -> dict:
        """
        " ``full`` trains the whole model; ``lora-r8`` trains rank-8 LoRA factors of every pointwise convolution and
        " the head; ``ffa-lora-r8`` keeps the A factors frozen and trains B and the head (FFA-LoRA)
        """
        if op == "full":
            return dict(kind="full", rank=0)
        kind, _, rank = op.rpartition("-")
        if kind not in ("lora", "ffa-lora") or not rank.startswith("r") or not rank[1:].isdigit() or int(rank[1:]) < 1:
            raise ValueError(f"Unknown federated operating point {op}; expected full, lora-r<rank> or ffa-lora-r<rank>")
        return dict(kind=kind, rank=int(rank[1:]))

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
        if family == "frozen_features":
            model["cut_entry"] = self.parse_feature_op(job["op"])["entry"]
        elif family in self.SPLIT_FAMILIES:
            # A variant may name its own cut (``cut``); otherwise the study's trainable_front_cut_entry
            variant = job.get("compression", {})
            model["cut_entry"] = variant.get("cut", model.get("trainable_front_cut_entry", "E3"))
            if family == "split_lora":
                # SplitLoRA: rank-``rank`` factors on the front and, with ``rear: lora`` (default), on the rear;
                # the factors start like the federated LoRA model of the same seed
                rank = int(variant["rank"])
                model.update(front_lora_rank=rank, rear_lora_rank=rank if variant.get("rear", "lora") == "lora" else 0,
                             lora_alpha=float(variant.get("alpha", rank)), lora_seed=int(job["seed"]))
            if family == "local_loss":
                # The client's auxiliary head: pooled linear classifier, or a hidden layer of ``aux_hidden`` units
                trainer["aux_hidden"] = int(variant.get("aux_hidden", 0))
        model.pop("trainable_front_cut_entry", None)
        model["num_classes"] = self.builders[job["dataset"]].num_classes
        resolved = dict(job=dict(job), dataset=self.builders[job["dataset"]].cfg, nn_model=model, sfl_trainer=trainer,
                        weighting=weighting)
        if family in self.SPLIT_FAMILIES:
            compression = {k: v for k, v in job.get("compression", {"method": "none"}).items()
                           if k not in self.SPLIT_VARIANT_KEYS}
            resolved["cut_compression"] = dict(compression, seed=int(job["seed"]))
        return resolved

    def execute(self, resolved: dict) -> dict:
        job = resolved["job"]
        family, builder = job["family"], self.builders[job["dataset"]]
        start = time.time()
        feature_op = self.parse_feature_op(job["op"]) if family == "frozen_features" else None
        data = builder.bundle(job["condition"], images=family != "frozen_features",
                              features_entry=feature_op["entry"] if feature_op else None,
                              feature_views=feature_op["views"] if feature_op else 0,
                              views_with_original=bool(feature_op and feature_op["views_with_original"]),
                              target=job.get("target", "source"), weighting=resolved["weighting"])
        # The model's random initialization (at least the new head) must not depend on earlier runs.
        torch.manual_seed(int(job["seed"]))
        model = NNModelFactory.create(NNModelFactory.create_args(resolved["nn_model"]))
        trainer = SflTrainerFactory.create(SflTrainerFactory.create_args({"sfl_trainer": resolved["sfl_trainer"]}))
        trainer.set_model(model).set_data(data)
        if family == "frozen_features" and feature_op["bits"] is not None:
            trainer.set_feature_codec(builder.feature_codec(feature_op["entry"], feature_op["bits"], feature_op["pool"]))
        if family == "raw_images":
            trainer.set_image_codec(ImageCodec(**self.parse_image_op(job["op"])))
        if family in self.SPLIT_FAMILIES:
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
