import torch
from torch.nn import functional as F


class SampleMetrics:
    """Keep CPU results only. The configured criterion may weight or rescale its loss."""

    def __init__(self):
        self.nll = []
        self.correct = []

    def update(self, logits, labels, predictions):
        self.nll.append(F.cross_entropy(logits.float(), labels, reduction="none").cpu())
        self.correct.append(predictions.eq(labels).float().cpu())

    def compute(self) -> dict:
        return {"nll": torch.cat(self.nll) if self.nll else torch.empty(0),
                "correct": torch.cat(self.correct) if self.correct else torch.empty(0)}
