"""Exercise the same factory and YAML path used by FedNodeVars."""
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from flex.fed_node.fed_node_vars import FedNodeVars
from flex.model_evaluator import (
    ModelEvaluatorABC, ModelEvaluatorFactory, ModelEvaluator_Classification,
    ModelEvaluator_GLUE, ModelEvaluator_Multilabel,
)
from flex.model_trainer import ModelEvaluator, SampleModelEvaluator


SECTIONS = Path(__file__).resolve().parents[1] / "yamls" / "model_evaluator"


@pytest.mark.parametrize("kind,expected", [
    ("default", ModelEvaluator),
    ("classification", ModelEvaluator_Classification),
    ("multilabel", ModelEvaluator_Multilabel),
    ("glue", ModelEvaluator_GLUE),
    ("sample", SampleModelEvaluator),
])
def test_evaluator_sections_through_node(kind, expected):
    config = yaml.safe_load((SECTIONS / f"{kind}.yaml").read_text(encoding="utf-8"))
    config.update(role="server", data_loader={"task_type": "nlp", "name": "cola"},
                  trainer={"legacy_eval_rng_compat": True})
    node = FedNodeVars(config)
    node.model = nn.Linear(3, 2)
    node.full_model = nn.Identity()
    multilabel = kind == "multilabel"
    node.loss_func = nn.BCEWithLogitsLoss() if multilabel else nn.CrossEntropyLoss()
    targets = torch.eye(2) if multilabel else torch.arange(2)
    node.data_loader = [(torch.eye(2) * 2 - 1, targets)]
    node.prepare_model_evaluator()

    evaluator = node.model_evaluator
    assert type(evaluator) is expected
    assert evaluator.model is node.full_model and evaluator.val_loader is node.data_loader
    assert evaluator.criterion is node.loss_func and evaluator.legacy_eval_rng_compat
    result = evaluator.evaluate()
    assert result["accuracy"] == 1.0
    if kind == "sample":
        assert evaluator.latest_samples["correct"].tolist() == [1., 1.]
    if kind == "multilabel":
        assert result["primary_metric"] == "f1_score"
    elif kind == "classification":
        assert "primary_metric" not in result
    else:
        assert result["primary_metric"] == "matthews_correlation"


def test_missing_section_and_legacy_sample_flag():
    for section, expected in [({}, ModelEvaluator), ({"record_samples": True}, SampleModelEvaluator)]:
        config = {"role": "server"}
        if section:
            config["model_evaluator"] = section
        args = ModelEvaluatorFactory.create_args(config)
        args.model = nn.Identity()
        args.data_loader = [(torch.eye(2), torch.arange(2))]
        first, second = (ModelEvaluatorFactory.create(args) for _ in range(2))
        assert type(first) is type(second) is expected
        first.evaluate()
        assert first.latest_metrics and not second.latest_metrics
        if section:
            assert first.latest_samples and not second.latest_samples


def test_custom_registration_does_not_replace_an_existing_evaluator():
    class Custom(ModelEvaluatorABC):
        def evaluate(self, average="macro", pipeline_test=False):
            self.latest_metrics = {"size": len(self.val_loader)}
            return self.latest_metrics

    class LocalFactory(ModelEvaluatorFactory):
        _registry = ModelEvaluatorFactory._registry.copy()

    LocalFactory.register("custom", Custom)
    args = LocalFactory.create_args({"type": "custom"})
    args.data_loader = [1, 2]
    custom = LocalFactory.create(args)
    assert custom.evaluate() == {"size": 2}
    custom.print_results()
    with pytest.raises(ValueError, match="already registered"):
        LocalFactory.register("default", Custom)
    with pytest.raises(TypeError, match="class"):
        LocalFactory.register("instance", Custom(None, []))
    with pytest.raises(TypeError, match="concrete"):
        LocalFactory.register("abstract", ModelEvaluatorABC)
    with pytest.raises(ValueError, match="Unknown model_evaluator.type"):
        ModelEvaluatorFactory.create(args)


def test_invalid_configuration_is_not_silently_downgraded():
    with pytest.raises(ValueError, match="record_samples"):
        ModelEvaluatorFactory.create_args({"type": "classification", "record_samples": True})
    with pytest.raises(TypeError, match="abstract"):
        ModelEvaluatorABC(None, [])
