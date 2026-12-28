"""Evaluator configuration and the runtime dependencies supplied by one node."""
from __future__ import annotations

from ..ml_utils.key_value_args import KeyValueArgs


class ModelEvaluatorArgs(KeyValueArgs):
    def __init__(self, config_dict: dict | None = None, is_clone_dict: bool = False):
        config = config_dict or {}
        # Accept a complete node YAML or just its model_evaluator section.
        section = config.get("model_evaluator", {} if "role" in config else config) or {}
        super().__init__(section, is_clone_dict)

        samples = section.get("record_samples", False)
        self.evaluator_type = section.get("type", "sample" if samples else "default")
        if samples and self.evaluator_type != "sample":
            raise ValueError("record_samples: true requires model_evaluator.type: sample")

        loader = config.get("data_loader") or {}
        task = loader.get("name") if loader.get("task_type") == "nlp" else None
        self.task_name = section.get("task_name", task)
        trainer = config.get("trainer") or {}
        self.legacy_eval_rng_compat = bool(section.get("legacy_eval_rng_compat",
                                                       trainer.get("legacy_eval_rng_compat", False)))
        self.model = None
        self.data_loader = None
        self.criterion = None
        self.device = "cpu"
