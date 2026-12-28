"""Explicit evaluator names. Each create() call owns fresh evaluation state."""
from __future__ import annotations

from inspect import isabstract

from .model_evaluator_abc import ModelEvaluatorABC
from .model_evaluator_args import ModelEvaluatorArgs
from .evaluator import (
    ModelEvaluator_Classification, ModelEvaluator_Default, ModelEvaluator_GLUE,
    ModelEvaluator_Multilabel, ModelEvaluator_Sample, ModelEvaluatorBatchObserver,
)


class ModelEvaluatorFactory:
    _registry = {
        "default": ModelEvaluator_Default,
        "classification": ModelEvaluator_Classification,
        "multilabel": ModelEvaluator_Multilabel,
        "glue": ModelEvaluator_GLUE,
        "sample": ModelEvaluator_Sample,
        "observer": ModelEvaluatorBatchObserver,
    }

    @staticmethod
    def create_args(config_dict: dict | None = None, is_clone_dict: bool = False) -> ModelEvaluatorArgs:
        return ModelEvaluatorArgs(config_dict, is_clone_dict)

    @classmethod
    def register(cls, name: str, evaluator: type[ModelEvaluatorABC]) -> None:
        if name in cls._registry:
            raise ValueError(f"Evaluator already registered: {name}")
        if not isinstance(evaluator, type) or not issubclass(evaluator, ModelEvaluatorABC) or isabstract(evaluator):
            raise TypeError("Register a concrete evaluator class derived from ModelEvaluatorABC")
        cls._registry[name] = evaluator

    @classmethod
    def create(cls, args: ModelEvaluatorArgs, **kwargs) -> ModelEvaluatorABC:
        evaluator = cls._registry.get(args.evaluator_type)
        if evaluator is None:
            raise ValueError(f"Unknown model_evaluator.type: {args.evaluator_type!r}")
        return evaluator.from_args(args, **kwargs)
