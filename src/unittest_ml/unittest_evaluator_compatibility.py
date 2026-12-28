"""Contracts used by scripts that construct or subclass the original evaluators."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from flex import model_trainer
from flex.model_trainer.model_evaluator import ModelEvaluator
from flex.model_trainer.sample_model_evaluator import SampleModelEvaluator


def test_rebinding_batch_callback_between_rounds():
    seen = []
    logits = torch.eye(2)
    evaluator = ModelEvaluator(nn.Identity(), [(logits, torch.arange(2))])
    evaluator._on_evaluate_batch = lambda *args: seen.append(len(args))
    evaluator.evaluate()
    evaluator._on_evaluate_batch = lambda *args, **kwargs: seen.append(kwargs["outputs"])
    evaluator.evaluate()
    assert len(seen) == 2 and seen[0] == 4
    torch.testing.assert_close(seen[1], logits)


@pytest.mark.parametrize("base", [ModelEvaluator, SampleModelEvaluator])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("with_outputs", [False, True])
def test_subclass_callbacks_keep_batch_boundaries_and_receive_only_valid_losses(base, legacy, with_outputs):
    observed = []

    class Observer(base):
        if with_outputs:
            def _on_evaluate_batch(self, labels, predictions, valid_mask, loss, *, outputs):
                observed.append((labels, predictions, valid_mask, loss, outputs))
        else:
            def _on_evaluate_batch(self, labels, predictions, valid_mask, loss):
                observed.append((labels, predictions, valid_mask, loss, None))

    loader = [(torch.eye(2), torch.tensor([-1, 2])),
              (torch.eye(2) * 2, torch.tensor([1, -1]))]
    criterion = nn.CrossEntropyLoss(reduction="none")
    model = nn.Identity()
    evaluator = Observer(model, loader, criterion, "cpu", "MRPC", legacy)
    with patch.object(model, "forward", wraps=model.forward) as forward:
        result = evaluator.evaluate()
    assert forward.call_count == len(observed) == len(loader)
    for (labels, predictions, mask, loss, outputs), (x, y) in zip(observed, loader):
        torch.testing.assert_close(labels, y)
        torch.testing.assert_close(predictions, x.argmax(1))
        torch.testing.assert_close(mask, (y >= 0) & (y < 2))
        torch.testing.assert_close(loss, criterion(x[mask], y[mask]))
        if with_outputs:
            torch.testing.assert_close(outputs, x)
    assert result["evaluation_status"] == "partial_labels"
    assert result["invalid_label_samples"] == 3
    assert result["predictions"] == [0, 1, 0, 1]
    assert result["primary_metric"] == "f1_score"
    if base is SampleModelEvaluator:
        torch.testing.assert_close(evaluator.latest_samples["nll"], observed[1][3])
        assert evaluator.latest_samples["correct"].tolist() == [0.0]


@pytest.mark.parametrize("base", [ModelEvaluator, SampleModelEvaluator])
def test_live_model_loader_and_metric_references_survive_repeated_evaluations(base):
    assert model_trainer.ModelEvaluator is ModelEvaluator
    assert model_trainer.SampleModelEvaluator is SampleModelEvaluator
    labels = torch.tensor([0, 1, 0])
    evaluator = base(nn.Identity(), [(torch.eye(2)[labels], labels)], task_name="cola")
    initial = evaluator.evaluate()
    assert initial is evaluator.latest_metrics
    initial["diagnostic"] = 42
    assert evaluator.latest_metrics["diagnostic"] == 42

    model = nn.Linear(2, 2, bias=False)
    assert evaluator.change_model(model, {"weight": torch.eye(2)}) is evaluator
    evaluator.val_loader = SimpleNamespace(test_data_loader=[(torch.eye(2), torch.tensor([1, 0]))])
    assert evaluator.evaluate()["accuracy"] == 0.0
    evaluator.update_model({"weight": torch.eye(2).flip(0)})
    latest = evaluator.evaluate()
    assert evaluator.model is model
    assert latest is evaluator.latest_metrics and latest is not initial
    assert latest["accuracy"] == 1.0 and latest["total_test_samples"] == 2
    assert latest["primary_score"] == latest["mcc"] == latest["matthews_correlation"]
    assert "diagnostic" not in latest and initial["total_test_samples"] == 3
    if base is SampleModelEvaluator:
        assert evaluator.latest_samples["correct"].tolist() == [1.0, 1.0]
