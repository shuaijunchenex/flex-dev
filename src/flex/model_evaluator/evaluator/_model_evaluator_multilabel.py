"""Multi-label classification, with exact-match accuracy and label-wise F1."""
from collections.abc import Mapping

import torch
from torch import nn

from ..model_evaluator_abc import ModelEvaluatorABC
from ..metrics.multilabel_metrics import MultilabelMetrics


class ModelEvaluator_Multilabel(ModelEvaluatorABC):
    default_criterion = nn.BCEWithLogitsLoss
    _multilabel_scores = staticmethod(MultilabelMetrics.scores)

    def evaluate(self, average="macro", pipeline_test: bool = False):
        if not isinstance(self.criterion, nn.BCEWithLogitsLoss):
            raise ValueError("Multilabel evaluation requires BCEWithLogitsLoss")
        return self._evaluate_multilabel(average, pipeline_test)

    def _evaluate_multilabel(self, average: str, pipeline_test: bool):
        """Stream sample-level exact matches and label counts at a 0.5 probability threshold."""
        if average not in ("micro", "macro", "weighted", "samples"):
            raise ValueError(f"Unsupported multi-label averaging: {average!r}")

        device = torch.device(self.device)
        self.model.eval()
        self.model = self.model.to(device)
        self.criterion.to(device)
        loader = getattr(self.val_loader, "test_data_loader", self.val_loader)
        label_counts = None
        sample_score_totals = torch.zeros(3, dtype=torch.float64)
        n_examples = correct = 0
        loss_sum = 0.0

        with torch.inference_mode():
            for inputs, labels in loader:
                if pipeline_test:
                    labels = labels[:1]
                if isinstance(inputs, Mapping):
                    inputs = {name: (value[:1] if pipeline_test else value).to(device)
                              if torch.is_tensor(value) else value for name, value in inputs.items()}
                elif torch.is_tensor(inputs):
                    inputs = (inputs[:1] if pipeline_test else inputs).to(device)

                logits = self.model(inputs).float()
                labels = labels.to(device=device, dtype=logits.dtype)
                if logits.ndim != 2 or logits.shape != labels.shape:
                    raise ValueError("Multi-label evaluation requires matching [batch, classes] logits and targets.")
                losses = nn.functional.binary_cross_entropy_with_logits(
                    logits, labels, weight=self.criterion.weight, pos_weight=self.criterion.pos_weight,
                    reduction="none",
                )
                predicted, target = logits.ge(0), labels.ge(0.5)
                true_positive = predicted & target
                correct += int(predicted.eq(target).all(dim=1).sum().item())
                n_examples += len(labels)
                loss_sum += float(losses.mean(dim=1).sum().item())

                counts = torch.stack((true_positive.sum(dim=0), predicted.sum(dim=0), target.sum(dim=0))).cpu()
                label_counts = counts if label_counts is None else label_counts + counts
                if average == "samples":
                    scores = self._multilabel_scores(true_positive.sum(dim=1), predicted.sum(dim=1), target.sum(dim=1))
                    sample_score_totals += scores.sum(dim=1).cpu()
                if pipeline_test:
                    break

        self.model = self.model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

        self.latest_metrics = {
            "label_format": "multilabel",
            "accuracy": None,
            "average_loss": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "micro_f1": None,
            "macro_f1": None,
            "total_test_samples": n_examples,
            "evaluation_status": "evaluated" if n_examples else "prediction_only",
            "primary_metric": "f1_score",
            "primary_score": None,
        }
        if label_counts is not None:
            per_label = self._multilabel_scores(*label_counts)
            micro = self._multilabel_scores(*label_counts.sum(dim=1))
            macro = per_label.mean(dim=1)
            if average == "micro":
                scores = micro
            elif average == "weighted":
                support = label_counts[2]
                scores = (per_label * support).sum(dim=1) / support.sum().clamp_min(1)
            elif average == "samples":
                scores = sample_score_totals / n_examples
            else:
                scores = macro
            precision, recall, f1 = scores.tolist()
            self.latest_metrics.update(
                accuracy=correct / n_examples, average_loss=loss_sum / n_examples,
                precision=precision, recall=recall, f1_score=f1, micro_f1=micro[2].item(),
                macro_f1=macro[2].item(), primary_score=f1,
            )
        return self.latest_metrics
