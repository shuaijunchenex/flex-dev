"""Per-sample NLL and correctness in valid-label loader order."""
from __future__ import annotations

from ._model_evaluator_default import ModelEvaluator_Default
from ..metrics.sample_metrics import SampleMetrics


class ModelEvaluator_Sample(ModelEvaluator_Default):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latest_samples = {}

    def evaluate(self, average="macro", pipeline_test: bool = False):
        self._samples = SampleMetrics()
        metrics = super().evaluate(average=average, pipeline_test=pipeline_test)
        self.latest_samples = self._samples.compute()
        del self._samples
        return metrics

    def _batch_loss_sum(self, outputs, labels, predictions, valid_mask, count):
        if count:
            self._samples.update(outputs[valid_mask], labels[valid_mask], predictions[valid_mask])
        # Even a prediction-only batch must advance a caller's observer.
        return super()._batch_loss_sum(outputs, labels, predictions, valid_mask, count)
