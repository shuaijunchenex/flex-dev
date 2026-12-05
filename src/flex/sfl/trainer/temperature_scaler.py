from __future__ import annotations

import torch
from torch.nn import functional as F


class TemperatureScaler:
    """
    " Temperature scaling: one scalar ``T`` fitted on validation logits, ``softmax(logits / T)``.

    It keeps every prediction's argmax and only removes over- or under-confidence, so the
    calibrated NLL is the log loss the same model would reach with honest probabilities.
    """

    MIN_T, MAX_T = 0.05, 20.0

    @staticmethod
    def fit(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None = None, steps: int = 50) -> float:
        logits, labels = logits.detach().float(), labels.detach().long()
        w = torch.ones(len(labels)) if weights is None else weights.detach().float()
        log_t = torch.zeros(1, requires_grad=True)
        optimizer = torch.optim.LBFGS([log_t], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            nll = F.cross_entropy(logits / log_t.exp(), labels, reduction="none")
            loss = (nll * w).sum() / w.sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(log_t.detach().exp().clamp(TemperatureScaler.MIN_T, TemperatureScaler.MAX_T))

    @staticmethod
    def nll(logits: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
        return F.cross_entropy(logits.float() / temperature, labels.long(), reduction="none")
