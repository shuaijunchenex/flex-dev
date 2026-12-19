from __future__ import annotations

from flex.ml_utils.training_utils import TrainingUtils
from ._model_trainer_split_client import ModelTrainer_SplitClient


class ModelTrainer_SplitLocal(ModelTrainer_SplitClient):
    """A single supervised front update with no pending server gradient."""

    def __init__(self, trainer_args):
        super().__init__(trainer_args)
        if not hasattr(self.model, "aux") or trainer_args.loss_func is None:
            raise ValueError("split_local needs an auxiliary head and a client loss")

    def local_step(self, inputs, labels, *, amp_dtype=None, scaler=None):
        optimizer = self.trainer_args.optimizer
        if optimizer is None:
            raise ValueError("split_local requires a client optimizer")
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        with TrainingUtils.make_autocast(self.device, amp_dtype is not None, amp_dtype):
            activation = self.model(inputs.to(self.device))
            loss = self.trainer_args.loss_func(self.model.aux(activation), labels.to(self.device))
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            # The runner advances the scale once both optimizers have reported.
        optimizer.zero_grad(set_to_none=True)
        return activation.detach()
