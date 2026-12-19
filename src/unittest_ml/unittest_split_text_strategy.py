from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import flex.fed_node  # noqa: F401  (initialize node strategy imports)
from flex.fed_strategy.strategy_args import StrategyArgs
from flex.ml_algorithms.loss_function_builder import LossFunctionBuilder
from flex.ml_algorithms.optimizer_builder import OptimizerBuilder
from flex.model_trainer.model_evaluator import ModelEvaluator
from flex.model_trainer.model_trainer_args import ModelTrainerArgs
from flex.model_trainer.model_trainer_factory import ModelTrainerFactory
from flex.ml_models.split.text_cut_payload import TextCutPayload
from flex.sfl_strategy.client_strategy_impl._split_client import SplitClientStrategy
from flex.sfl_strategy.runner_strategy_impl._split_runner import SplitRunnerStrategy
from flex.sfl_strategy.server_strategy_impl._split_server import SplitServerStrategy


class _TextFront(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Embedding(16, 4)
        self.embeddings.requires_grad_(False)
        self.adapter = nn.Linear(4, 4, bias=False)
        self.dropout = nn.Dropout(0)
        self.register_buffer("bookkeeping", torch.ones(3, dtype=torch.long))

    def forward(self, input_ids, attention_mask):
        return TextCutPayload(self.dropout(self.adapter(self.embeddings(input_ids))), attention_mask)


class _TextRear(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(4, 3)

    def forward(self, payload):
        mask = payload.attention_mask[..., None]
        return self.head((payload.hidden_states * mask).sum(dim=1) / mask.sum(dim=1))


class _Node:
    def __init__(self, node_id, model, role, criterion, n_examples):
        self.node_id = node_id
        builder = OptimizerBuilder(model.parameters(), {"optimizer": {"type": "sgd", "lr": 0.1}})
        optimizer = builder.build() if any(p.requires_grad for p in model.parameters()) else None
        args = ModelTrainerArgs()
        args.set_trainer_args(model, optimizer, criterion, None, f"split_{role}")
        self.node_var = SimpleNamespace(model=model, device="cpu", optimizer=optimizer,
                                        optimizer_builder=builder, trainer=ModelTrainerFactory.create(args),
                                        data_sample_num=n_examples, persistent_optimizer_state=None)
        strategy = SplitClientStrategy if role == "client" else SplitServerStrategy
        self.strategy = strategy(StrategyArgs({"role": role, "strategy_name": "split"}), self)

    def set_client_nodes(self, nodes):
        self.client_nodes = list(nodes)

    def set_server_node(self, node):
        self.server_node = node


class _BatchView:
    def __init__(self, inputs, labels):
        self.inputs, self.labels = inputs, labels

    def train_batches(self, round_id, epoch):
        return [(self.inputs, self.labels)]


class TestSplitTextStrategy:
    @pytest.mark.parametrize("front,configured,expected", [
        ("fedavg", "fedavg_equal", "fedavg"),
        ("factor_avg", "rbla_plus", "fedavg"),
        ("rbla_plus", "fedavg", "rbla_plus"),
    ])
    def test_conflicting_aggregation_fails_before_training(self, front, configured, expected):
        node = SimpleNamespace(node_var=SimpleNamespace(
            aggregation_method=SimpleNamespace(aggregated_method=configured)))
        strategy = SplitServerStrategy(StrategyArgs({"role": "server", "strategy_name": "split"}), node)
        with pytest.raises(ValueError, match=f"aggregation.method={expected}"):
            strategy.initialize([], {"front_sync": front, "rear_mode": "round_average"})

    @pytest.mark.parametrize("front,method", [("rbla_plus", "rbla_plus"), ("factor_avg", "fedavg")])
    def test_front_aggregator_is_injected_without_sharing_rear_state(self, front, method, monkeypatch):
        from flex.sfl.protocol import front_sync

        aggregator = SimpleNamespace(aggregated_method=method)
        node = SimpleNamespace(node_var=SimpleNamespace(aggregation_method=aggregator,
                                                       model=torch.nn.Linear(3, 1), optimizer=None))
        strategy = SplitServerStrategy(StrategyArgs({"role": "server", "strategy_name": "split"}), node)
        monkeypatch.setattr(strategy, "_prepare_rear", lambda: None)
        monkeypatch.setattr(front_sync, "build_lora_scale_profile", lambda model: {"a": SimpleNamespace(rank=2)})
        client = SimpleNamespace(node_id="a", node_var=node.node_var,
                                 strategy=SimpleNamespace(export_front=lambda: {"weight": torch.ones(2)}))
        strategy.initialize([client], {"front_sync": front, "rear_mode": "round_average"})
        assert strategy.front_sync.aggregator is aggregator
        assert strategy.rear_state.aggregator is not aggregator
        assert strategy.rear_state.aggregator.aggregated_method == "fedavg"

    @staticmethod
    def _batch():
        return ({"input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]]),
                 "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]])},
                torch.tensor([[1., 0., 1.], [0., 1., 0.]]))

    def test_multilabel_runner_matches_unsplit_and_counts_cut_tensors(self):
        front, rear = _TextFront(), _TextRear()
        reference_front, reference_rear = copy.deepcopy(front), copy.deepcopy(rear)
        inputs, labels = self._batch()
        criterion = LossFunctionBuilder.build({"type": "BCEWithLogitsLoss"})
        optimizer = torch.optim.SGD([*reference_front.parameters(), *reference_rear.parameters()], lr=0.1)
        payload = reference_front(**inputs)
        logits = reference_rear(payload)
        expected_loss = criterion(logits, labels)
        expected_loss.backward()
        optimizer.step()

        client = _Node("client.1", front, "client", criterion, len(labels))
        server = _Node("server", rear, "server", criterion, len(labels))
        runner = SplitRunnerStrategy(None, StrategyArgs({"role": "runner", "strategy_name": "split"}),
                                     [client], server)
        runner.configure({"protocol": {"front_sync": "fedavg", "rear_mode": "shared", "rounds": 1,
                                       "local_epochs": 1, "participant_order": "fixed"}, "run": {"seed": 0}},
                         {client.node_id: _BatchView(inputs, labels)}, on_round_end=lambda *_: None)
        runner.run()

        torch.testing.assert_close(front.state_dict(), reference_front.state_dict())
        torch.testing.assert_close(rear.state_dict(), reference_rear.state_dict())
        row = runner.train_rows[0]
        assert row["loss_sum"] == pytest.approx(expected_loss.item() * len(labels))
        assert row["correct"] == int(logits.ge(0).eq(labels.bool()).all(dim=1).sum())
        payload_bytes = payload.hidden_states.numel() * payload.hidden_states.element_size()
        mask_bytes = inputs["attention_mask"].numel() * inputs["attention_mask"].element_size()
        adapter_bytes = front.adapter.weight.numel() * front.adapter.weight.element_size()
        assert runner.traffic[client.node_id] == {
            "activation_up": payload_bytes + mask_bytes,
            "label_up": labels.numel() * labels.element_size(),
            "cut_grad_down": payload_bytes,
            "adapter_up": adapter_bytes,
            "adapter_down": adapter_bytes,
        }
        assert set(client.strategy.export_front()) == {"adapter.weight"}

    def test_frozen_encoder_uses_eval_and_receives_no_cut_gradient(self):
        front = _TextFront().requires_grad_(False)
        front.dropout.p = 0.8
        inputs, labels = self._batch()
        criterion = nn.BCEWithLogitsLoss()
        client = _Node("client.1", front, "client", criterion, len(labels))
        server = _Node("server", _TextRear(), "server", criterion, len(labels))
        payload = client.strategy.forward(inputs)
        assert not front.training
        assert not payload.hidden_states.requires_grad
        assert torch.equal(payload.attention_mask, inputs["attention_mask"])
        gradient, _, _ = server.strategy.step(payload, labels, need_cut_grad=client.strategy.needs_cut_grad)
        assert gradient is None
        assert client.strategy.export_front() == {}

    def test_evaluator_reports_exact_match_and_label_f1(self):
        logits = torch.tensor([[3., -1., 2.], [-1., 4., 2.]])
        labels = torch.tensor([[1., 0., 1.], [1., 1., 0.]])
        evaluator = ModelEvaluator(nn.Identity(), [(logits[:1], labels[:1]), (logits[1:], labels[1:])],
                                   criterion=nn.BCEWithLogitsLoss())
        metrics = evaluator.evaluate()
        assert metrics["accuracy"] == 0.5
        assert metrics["micro_f1"] == pytest.approx(0.75)
        assert metrics["macro_f1"] == pytest.approx(7 / 9)
        assert metrics["average_loss"] == pytest.approx(nn.functional.binary_cross_entropy_with_logits(logits, labels).item())
        assert evaluator.evaluate(pipeline_test=True)["total_test_samples"] == 1
