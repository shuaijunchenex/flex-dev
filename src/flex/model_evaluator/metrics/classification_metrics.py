import math

from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score


class ClassificationMetrics:
    @staticmethod
    def compute(
        all_labels,
        all_preds,
        avg_loss,
        total_samples,
        average,
        predictions=None,
        invalid_label_samples=0,
    ):
        if total_samples == 0:
            metrics = {
                "accuracy": None,
                "average_loss": None,
                "perplexity": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "matthews_correlation": None,
                "mcc": None,
                "total_test_samples": 0,
                "total_prediction_samples": len(predictions or []),
                "invalid_label_samples": invalid_label_samples,
                "evaluation_status": "prediction_only",
                "predictions": predictions or [],
            }
            return metrics

        mcc = matthews_corrcoef(all_labels, all_preds)
        metrics = {
            "accuracy": accuracy_score(all_labels, all_preds),
            "average_loss": avg_loss,
            "perplexity": math.exp(min(avg_loss, 20.0)),  # clamp to avoid overflow
            "precision": precision_score(all_labels, all_preds, average=average, zero_division=0),
            "recall": recall_score(all_labels, all_preds, average=average, zero_division=0),
            "f1_score": f1_score(all_labels, all_preds, average=average, zero_division=0),
            "matthews_correlation": mcc,
            "mcc": mcc,  # alias for backward compat
            "total_test_samples": total_samples,
            "invalid_label_samples": invalid_label_samples,
            "evaluation_status": (
                "partial_labels" if invalid_label_samples > 0 else "evaluated"
            ),
        }
        if invalid_label_samples > 0:
            metrics["total_prediction_samples"] = len(predictions or [])
            metrics["predictions"] = predictions or []

        return metrics
