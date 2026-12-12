"""Backward-compatible import for the default single-model evaluator."""
from ..model_evaluator.evaluator._model_evaluator_default import ModelEvaluator_Default as ModelEvaluator

__all__ = ["ModelEvaluator"]
