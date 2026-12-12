from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from flex.model_trainer.temperature_scaler import TemperatureScaler


class MlpTermFitter:
    """
    " The estimator family on vector data: an MLP trained by weighted cross-entropy.

    ``fit`` holds out ``val_fraction`` of the (weighted) training data and keeps the epoch with
    the lowest weighted validation loss; with ``calibrate`` it then fits a temperature on the same
    held-out data. With ``groups`` the model has one output block per group (a group-conditional
    estimator); without, one pooled output.
    """

    def __init__(self, hidden: int = 128, depth: int = 2, epochs: int = 300, lr: float = 3e-3,
                 weight_decay: float = 1e-4, batch_size: int = 512, val_fraction: float = 0.2,
                 patience: int = 30, calibrate: bool = False, seed: int = 0, device: str = "cpu"):
        self.hidden, self.depth, self.epochs, self.lr = hidden, depth, epochs, lr
        self.weight_decay, self.batch_size, self.val_fraction = weight_decay, batch_size, val_fraction
        self.patience, self.calibrate, self.seed, self.device = patience, calibrate, seed, torch.device(device)
        self.model: nn.Module | None = None
        self.temperature = 1.0
        self.num_classes = 0
        self.num_groups = 1
        return

    @staticmethod
    def from_config(config: dict, seed: int = 0) -> MlpTermFitter:
        return MlpTermFitter(seed=seed, **config)

    def _network(self, dim: int, outputs: int) -> nn.Module:
        layers, width = [], dim
        for _ in range(self.depth):
            layers += [nn.Linear(width, self.hidden), nn.ReLU()]
            width = self.hidden
        layers.append(nn.Linear(width, outputs))
        return nn.Sequential(*layers).to(self.device)

    def _logits(self, x, groups):
        out = self.model(x)
        if groups is None:
            return out
        return out.view(len(x), self.num_groups, self.num_classes)[torch.arange(len(x), device=x.device), groups]

    def fit(self, x: np.ndarray, y: np.ndarray, *, num_classes: int, groups: np.ndarray | None = None,
            num_groups: int = 1, weights: np.ndarray | None = None) -> MlpTermFitter:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.num_classes, self.num_groups = num_classes, num_groups if groups is not None else 1
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(y, dtype=torch.long, device=self.device)
        g = None if groups is None else torch.as_tensor(groups, dtype=torch.long, device=self.device)
        w = torch.ones(len(y), device=self.device) if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        order = torch.as_tensor(rng.permutation(len(y)), device=self.device)
        n_val = max(1, int(round(self.val_fraction * len(y))))
        val, train = order[:n_val], order[n_val:]
        self.model = self._network(x.shape[1], self.num_classes * self.num_groups)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, since = float("inf"), None, 0
        for _ in range(self.epochs):
            self.model.train()
            perm = train[torch.as_tensor(rng.permutation(len(train)), device=self.device)]
            for s in range(0, len(perm), self.batch_size):
                b = perm[s:s + self.batch_size]
                nll = F.cross_entropy(self._logits(x[b], None if g is None else g[b]), y[b], reduction="none")
                loss = (nll * w[b]).sum() / w[b].sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            self.model.eval()
            with torch.no_grad():
                nll = F.cross_entropy(self._logits(x[val], None if g is None else g[val]), y[val], reduction="none")
                score = float((nll * w[val]).sum() / w[val].sum())
            if score < best - 1e-6:
                best, since = score, 0
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                since += 1
                if since >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        if self.calibrate:
            self.model.eval()
            with torch.no_grad():
                logits = self._logits(x[val], None if g is None else g[val])
            self.temperature = TemperatureScaler.fit(logits.cpu(), y[val].cpu(), w[val].cpu())
        return self

    def nll(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
        """
        " Per-sample negative log-likelihood (nats), temperature-scaled when calibrated
        """
        self.model.eval()
        with torch.no_grad():
            x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
            y = torch.as_tensor(y, dtype=torch.long, device=self.device)
            g = None if groups is None else torch.as_tensor(groups, dtype=torch.long, device=self.device)
            return F.cross_entropy(self._logits(x, g) / self.temperature, y, reduction="none").cpu().numpy()
