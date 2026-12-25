"""GLUE task names select a primary metric without changing the prediction loop."""
from ._model_evaluator_classification import ModelEvaluator_Classification


_GLUE_PRIMARY_METRIC: dict[str, str] = {
    "cola":  "matthews_correlation",
    "sst2":  "accuracy",
    "mrpc":  "f1_score",       # also reports accuracy
    "qqp":   "f1_score",       # also reports accuracy
    "mnli":  "accuracy",
    "qnli":  "accuracy",
    "rte":   "accuracy",
    "wnli":  "accuracy",
    "stsb":  "pearson",        # regression task
}


class ModelEvaluator_GLUE(ModelEvaluator_Classification):
    def _compute_metrics(self, *args, **kwargs):
        metrics = super()._compute_metrics(*args, **kwargs)
        primary = _GLUE_PRIMARY_METRIC.get(self.task_name)
        if primary is not None:
            metrics["primary_metric"] = primary
            metrics["primary_score"] = metrics.get(primary, 0.0) if metrics["total_test_samples"] else None
        return metrics
