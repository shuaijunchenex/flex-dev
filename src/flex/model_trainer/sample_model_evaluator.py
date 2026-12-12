"""Backward-compatible import for per-sample evaluation."""
from ..model_evaluator.evaluator._model_evaluator_sample import ModelEvaluator_Sample as SampleModelEvaluator

__all__ = ["SampleModelEvaluator"]
