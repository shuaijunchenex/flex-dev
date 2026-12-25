"""Public contract and model ownership shared by single-model evaluators."""
from abc import ABC, abstractmethod
from typing import Optional

from torch import nn

from ..ml_utils import console
from .model_evaluator_args import ModelEvaluatorArgs


class ModelEvaluatorABC(ABC):
    """Hold live references so a strategy may replace its model or loader between rounds."""

    default_criterion = nn.CrossEntropyLoss

    def __init__(self, model, val_loader, criterion=None, device="cpu",
                 task_name: Optional[str] = None, legacy_eval_rng_compat: bool = False):
        self.model = model
        self.val_loader = val_loader
        self.device = device
        self.task_name = (task_name or "").lower()
        self.legacy_eval_rng_compat = legacy_eval_rng_compat
        self.criterion = criterion if criterion is not None else self.default_criterion()
        self.latest_metrics = {}

    @classmethod
    def from_args(cls, args: ModelEvaluatorArgs, **kwargs):
        """Create a fresh instance without retaining a second copy of the node's runtime bindings."""
        return cls(args.model, args.data_loader, args.criterion, args.device, task_name=args.task_name,
                   legacy_eval_rng_compat=args.legacy_eval_rng_compat, **kwargs)

    @abstractmethod
    def evaluate(self, average="macro", pipeline_test: bool = False) -> dict:
        """Return the metrics for this run and store them in latest_metrics."""
        raise NotImplementedError

    def change_model(self, model, weight=None):
        if weight is not None:
            model.load_state_dict(weight, strict=True)
        self.model = model
        # Keep on CPU — callers should move to device before evaluate()
        return self

    def update_model(self, weight):
        self.model.load_state_dict(weight, strict=True)

    def print_results(self):
        """
        Pretty-print the latest evaluation metrics.
        Should be called after evaluate().
        """

        if not self.latest_metrics:
            console.error("No evaluation metrics available. run .evaluate() first.")
            return

        m = self.latest_metrics
        console.info("Evaluation Summary:")

        if m.get("evaluation_status") == "prediction_only":
            console.warn(
                "  - No valid labels were available; supervised metrics were not "
                "computed."
            )
            console.info(
                f"  - Predictions : {m.get('total_prediction_samples', 0)}"
            )
            console.info(
                f"  - Invalid labels: {m.get('invalid_label_samples', 0)}"
            )
            return

        required = {"average_loss", "accuracy", "total_test_samples"}
        if m.get("label_format") == "multilabel":
            required.update(("micro_f1", "macro_f1"))
        else:
            required.update(("precision", "recall", "f1_score"))
        if not required.issubset(m):
            console.info(str(m))
            return

        # ── Task context ───────────────────────────────────────────────
        if self.task_name:
            primary = m.get("primary_metric", "—")
            score   = m.get("primary_score", 0.0)
            if isinstance(score, float):
                console.info(f"  * Task ({self.task_name}) → {primary}: {score:.4f}")

        if m.get("label_format") == "multilabel":
            console.info(f"  - BCE loss   : {m['average_loss']:.4f}")
            console.info(f"  - Exact match: {m['accuracy'] * 100:.2f}%")
            console.info(f"  - F1 micro   : {m['micro_f1']:.4f}")
            console.info(f"  - F1 macro   : {m['macro_f1']:.4f}")
            console.info(f"  - Samples    : {m['total_test_samples']}")
            return

        console.info(f"  - Loss        : {m['average_loss']:.4f}")
        console.info(f"  - Perplexity  : {m.get('perplexity', 0.0):.4f}")
        console.info(f"  - Accuracy    : {m['accuracy'] * 100:.2f}%")
        console.info(f"  - Precision   : {m['precision']:.4f}")
        console.info(f"  - Recall      : {m['recall']:.4f}")
        console.info(f"  - F1-Score    : {m['f1_score']:.4f}")
        console.info(f"  - MCC         : {m.get('matthews_correlation', 0.0):.4f}")
        console.info(f"  - Samples     : {m['total_test_samples']}")
        return

    # ── Convenience accessors ──────────────────────────────────────────────
    def get_accuracy(self):
        """Quick access to accuracy."""
        return self.latest_metrics.get('accuracy', None)

    def get_loss(self):
        """Quick access to average loss."""
        return self.latest_metrics.get('average_loss', None)

    def get_perplexity(self) -> Optional[float]:
        """Quick access to perplexity (NLP)."""
        return self.latest_metrics.get('perplexity', None)

    def get_matthews_correlation(self) -> Optional[float]:
        """Quick access to Matthews Correlation Coefficient (e.g. CoLA)."""
        return self.latest_metrics.get('matthews_correlation', None)

    def get_primary_score(self) -> Optional[float]:
        """Quick access to the task-specific primary metric score."""
        return self.latest_metrics.get('primary_score', None)
