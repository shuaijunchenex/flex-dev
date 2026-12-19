"""Indexed training and evaluation must work with a plain classifier and no split runner."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from flex.ml_data_loader.client_data_bundle import ClientDataBundle
from flex.ml_models.split.classification_head import ClassificationHeadFactory
from flex.ml_utils.analysis.training_record import TrainingRecord
from flex.model_trainer.indexed_classification import IndexedClassification


@pytest.fixture
def rows():
    return ClientDataBundle(
        labels=torch.tensor([0, 1, 1, 0, 0, 1]),
        split=np.repeat(["train", "val", "test"], 2),
        clients=np.array(["a", "b"] * 3), groups=torch.zeros(6, dtype=torch.long), num_classes=2,
        train_weights=torch.tensor([3., 1., 0., 0., 0., 0.]),
        eval_weights=torch.tensor([0., 0., 4., 1., 1., 3.]))


def test_weighted_training_and_evaluation_use_independent_weights(rows):
    task = IndexedClassification(rows, sample_weighting="target", record_per_sample=True, calibrate=False)
    logits = torch.tensor([[2., 0.]] * 6, requires_grad=True)
    loss = task.loss(logits[:2], rows.indices("train"))
    losses = cross_entropy(logits[:2], rows.labels[:2], reduction="none")
    torch.testing.assert_close(loss, (3 * losses[0] + losses[1]) / 4)
    loss.backward()
    visits = []

    def predict(idx, split, epoch):
        assert not torch.is_grad_enabled()
        visits.append((split, epoch))
        return logits[idx]

    metrics = task.evaluate(2, predict, TrainingRecord("plain"))
    assert visits == [("val", 2), ("test", 2)]
    assert metrics["val_acc"] == pytest.approx(0.2)
    assert metrics["test_acc"] == pytest.approx(0.25)
    assert metrics["test_correct"] == [1, 0]


def test_index_order_and_per_client_payloads(rows):
    idx = torch.tensor([2, 5, 0])
    assert [batch.tolist() for batch in rows.batches(idx, 2)] == [[2, 5], [0]]
    assert rows.bytes_by_client(idx, np.array([5, 7, 8])) == {"a": 13, "b": 7}
    for sizes in (np.array([1, 2]), np.array([1, 2, -3]), np.array([1., 2., 0.5])):
        with pytest.raises(ValueError):
            rows.bytes_by_client(idx, sizes)


def test_head_factory_uses_the_backbone_embedding_size():
    model = SimpleNamespace(EMBED=5, head=nn.Linear(5, 2))
    args = dict(num_classes=2, num_groups=3, device="cpu")
    original = model.head
    assert ClassificationHeadFactory.create(model, kind="plain", hidden=0, **args) is original
    conditional = ClassificationHeadFactory.create(model, kind="group_conditional", hidden=3, **args)
    assert model.head is original
    assert conditional(torch.ones(2, 5), torch.tensor([0, 2])).shape == (2, 2)
    replacement = ClassificationHeadFactory.create(model, kind="plain", hidden=4, **args)
    assert model.head is replacement
    assert replacement(torch.ones(2, 5)).shape == (2, 2)
