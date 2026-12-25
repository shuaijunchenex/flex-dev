"""Shared evaluation behaviour for ordinary classifiers and client model providers."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from flex.model_trainer.client_model_evaluator import ClientModelEvaluator
from flex.model_trainer.model_evaluator import ModelEvaluator
from flex.model_trainer.sample_model_evaluator import SampleModelEvaluator


def test_client_evaluator_uses_the_requested_roster_and_ordinary_models():
    logits = torch.tensor([[1., 0.], [0., 2.]])
    loader = DataLoader(TensorDataset(logits, torch.tensor([0, 1])), batch_size=2)
    views = {cid: SimpleNamespace(monitor_loader=loader, final_loader=loader, domain=cid)
             for cid in ("a", "b", "c")}
    calls = []

    def model_for(client_id):
        calls.append(client_id)
        return nn.Identity()

    evaluator = ClientModelEvaluator(model_for=model_for, views=views, device="cpu",
                                     num_classes=2, client_ids=["c", "a"])
    rng = torch.get_rng_state()
    rows, result = evaluator.evaluate("monitor")
    assert torch.equal(rng, torch.get_rng_state())
    assert calls == [row["client_id"] for row in rows] == ["c", "a"]
    assert result["accuracy"] == 1 and result["measured_clients"] == 2
    assert result["worst_client"] == "c"  # A tie follows the requested roster, not the order of views.
    probabilities, labels = evaluator.predict_proba("a", "final")
    torch.testing.assert_close(torch.from_numpy(probabilities), torch.softmax(logits, dim=1))
    assert labels.tolist() == [0, 1]


@pytest.mark.parametrize("legacy", [False, True])
def test_sample_evaluator_ignores_criterion_rescaling_and_skips_invalid_labels(legacy):
    logits = torch.tensor([[1., 0.], [0., 1.], [0., 2.], [1., 4.]])
    labels = torch.tensor([-1, -1, 0, 1])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    model = nn.Identity()
    criterion = nn.CrossEntropyLoss(reduction="none")
    criterion.register_forward_hook(lambda module, args, loss: 2 * loss)
    evaluator = SampleModelEvaluator(model, loader, criterion, legacy_eval_rng_compat=legacy)
    with patch.object(model, "forward", wraps=model.forward) as forward:
        metrics = evaluator.evaluate()
        assert forward.call_count == len(loader)
    assert metrics["total_test_samples"] == 2
    nll = F.cross_entropy(logits[2:], labels[2:], reduction="none")
    assert metrics["average_loss"] == pytest.approx(2 * nll.mean().item())
    torch.testing.assert_close(evaluator.latest_samples["nll"], nll)
    assert evaluator.latest_samples["correct"].tolist() == [0., 1.]


def test_weighted_criterion_preserves_metrics_and_records_unweighted_sample_nll():
    logits = torch.tensor([[1., 0.], [0., 1.], [0., 2.]])
    labels = torch.tensor([0, 1, 0])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 3.]), reduction="none")
    evaluator = SampleModelEvaluator(nn.Identity(), loader, criterion)
    assert evaluator.evaluate() == ModelEvaluator(nn.Identity(), loader, criterion).evaluate()
    torch.testing.assert_close(evaluator.latest_samples["nll"], F.cross_entropy(logits, labels, reduction="none"))
