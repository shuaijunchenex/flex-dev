"""Single-label classification, including partially labeled and prediction-only splits."""
from inspect import Parameter, signature

import torch
from torch import nn

from ...ml_utils import console
from ...ml_utils.tqdm_utils import pbar
from ...ml_utils.training_utils import TrainingUtils
from ..metrics.classification_metrics import ClassificationMetrics
from ..model_evaluator_abc import ModelEvaluatorABC


class ModelEvaluator_Classification(ModelEvaluatorABC):
    # Direct constructors and YAMLs without an override retain automatic AMP.
    amp_dtype = None

    @classmethod
    def from_args(cls, args, **kwargs):
        evaluator = super().from_args(args, **kwargs)
        evaluator.amp_dtype = args.get("amp_dtype")
        return evaluator

    def _batch_loss_sum(self, outputs, labels, predictions, valid_mask, count):
        if count:
            loss = self.criterion(outputs[valid_mask], labels[valid_mask])
            loss_sum = loss.sum().item() if loss.ndim else loss.item() * count
        else:
            loss = outputs.new_empty(0)
            loss_sum = 0.0
        if self._hook_uses_outputs:
            self._on_evaluate_batch(labels, predictions, valid_mask, loss, outputs=outputs)
        else:
            self._on_evaluate_batch(labels, predictions, valid_mask, loss)
        return loss_sum

    def _on_evaluate_batch(self, labels, predictions, valid_mask, loss, *, outputs=None):
        """Observe a full batch, with loss computed on valid targets only."""
        return

    def _compute_metrics(self, *args, **kwargs):
        return ClassificationMetrics.compute(*args, **kwargs)

    def evaluate(self, average="macro", pipeline_test: bool = False):
        if isinstance(self.criterion, nn.BCEWithLogitsLoss):
            raise ValueError("Use the multilabel or default evaluator for BCEWithLogitsLoss")
        if self.legacy_eval_rng_compat:
            return self._evaluate_legacy(average=average, pipeline_test=pipeline_test)
        return self._evaluate_classification(average, pipeline_test, legacy=False)

    def _evaluate_legacy(self, average="macro", pipeline_test: bool = False):
        return self._evaluate_classification(average, pipeline_test, legacy=True)

    def _evaluate_classification(self, average, pipeline_test, *, legacy):
        # Hooks can change between rounds. Check once per pass, never retry a failed callback.
        params = signature(self._on_evaluate_batch).parameters
        self._hook_uses_outputs = "outputs" in params or any(p.kind == Parameter.VAR_KEYWORD for p in params.values())
        self.model.eval()
        self.model = self.model.to(self.device)
        all_preds, all_labels = [], []
        prediction_outputs = None
        invalid_label_samples = 0
        total_loss, total_samples = 0.0, 0
        total_correct = 0

        if pipeline_test:
            console.info("[ModelEvaluator] pipeline_test mode — evaluating on ONE sample only.")

        # Legacy experiments iterate the loader directly, with no autocast or progress wrapper.
        loader = getattr(self.val_loader, "test_data_loader", self.val_loader)
        loop = loader if legacy else pbar(loader, desc="Evaluating", leave=False, ncols=100)
        dtype = TrainingUtils.resolve_amp_dtype(self.device, self.amp_dtype) if self.amp_dtype and not legacy else None
        with torch.inference_mode(), TrainingUtils.make_autocast(self.device, enabled=not legacy, dtype=dtype):
            for inputs, labels in loop:
                if legacy:
                    if hasattr(inputs, "to"):
                        inputs = inputs.to(self.device, non_blocking=True)
                    elif isinstance(inputs, dict):
                        inputs = {k: v.to(self.device, non_blocking=True) if hasattr(v, "to") else v
                                  for k, v in inputs.items()}
                    labels = labels.to(self.device).long()
                else:
                    if hasattr(inputs, "to"):
                        inputs = TrainingUtils.to_device(inputs, self.device)
                    elif isinstance(inputs, dict):
                        inputs = {k: TrainingUtils.to_device(v, self.device) if hasattr(v, "to") else v
                                  for k, v in inputs.items()}
                    labels = TrainingUtils.to_device(labels, self.device).long()

                if pipeline_test:
                    if hasattr(inputs, "items") and hasattr(inputs, "keys"):
                        inputs = type(inputs)({k: v[:1] if torch.is_tensor(v) else v for k, v in inputs.items()})
                    elif torch.is_tensor(inputs):
                        inputs = inputs[:1]
                    labels = labels[:1]

                outputs = self.model(inputs)
                if dtype == torch.float16:
                    outputs = outputs.float()

                num_classes = outputs.shape[1] if outputs.dim() > 1 else 1
                predicted = outputs.argmax(dim=1)
                valid_mask = (labels >= 0) & (labels < num_classes)
                invalid_count = int((~valid_mask).sum().item())
                if invalid_count > 0:
                    if invalid_label_samples == 0:
                        min_label = labels.min().item()
                        max_label = labels.max().item()
                        console.warn(
                            "Label values out of range "
                            f"[{min_label}, {max_label}] for num_classes={num_classes}. "
                            "Invalid labels will not be changed and will be excluded "
                            "from loss and metrics. If all labels are invalid (as in a "
                            "GLUE test split), predictions will be returned without "
                            "supervised metrics."
                        )
                    if prediction_outputs is None:
                        prediction_outputs = list(all_preds)
                    invalid_label_samples += invalid_count

                if prediction_outputs is not None:
                    prediction_outputs.extend(predicted.cpu().tolist())

                valid_count = int(valid_mask.sum().item())
                batch_loss = self._batch_loss_sum(outputs, labels, predicted, valid_mask, valid_count)
                if valid_count > 0:
                    valid_labels = labels[valid_mask]
                    valid_predictions = predicted[valid_mask]

                    total_loss += batch_loss
                    total_samples += valid_count
                    all_preds.extend(valid_predictions.cpu().tolist())
                    all_labels.extend(valid_labels.cpu().tolist())

                    if not legacy:
                        total_correct += int((valid_predictions == valid_labels).sum().item())
                        loop.set_postfix(acc=f"{total_correct / total_samples:.4f}",
                                         loss=f"{batch_loss / valid_count:.4f}")
                elif not legacy:
                    loop.set_postfix(status="prediction_only")

                del inputs, labels, outputs
                if pipeline_test:
                    break

        avg_loss = total_loss / total_samples if total_samples > 0 else None
        self.latest_metrics = self._compute_metrics(
            all_labels,
            all_preds,
            avg_loss,
            total_samples,
            average,
            predictions=prediction_outputs,
            invalid_label_samples=invalid_label_samples,
        )

        self.model = self.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        del all_preds, all_labels
        return self.latest_metrics
