"""Preserve automatic BCE and GLUE dispatch for existing callers."""
from torch import nn

from ._model_evaluator_glue import ModelEvaluator_GLUE
from ._model_evaluator_multilabel import ModelEvaluator_Multilabel


class ModelEvaluator_Default(ModelEvaluator_GLUE, ModelEvaluator_Multilabel):
    """Select the evaluation path from the current criterion on every call."""

    default_criterion = nn.CrossEntropyLoss

    def evaluate(self, average="macro", pipeline_test: bool = False):
        if isinstance(self.criterion, nn.BCEWithLogitsLoss):
            return self._evaluate_multilabel(average, pipeline_test)
        return super().evaluate(average, pipeline_test)
