"""Offline checks for the new factory presets and grouped text SFL entry."""
from pathlib import Path

import pytest
import torch
import yaml

from flex.ml_models import NNModelFactory


class TestSflModelVariants:
    @staticmethod
    def _model_args(name, **overrides):
        preset = Path(__file__).resolve().parents[1] / "yamls" / "nn_model" / f"{name}.yaml"
        config = yaml.safe_load(preset.read_text(encoding="utf-8"))["nn_model"]
        return {**config, **overrides}

    @staticmethod
    def _build(config):
        return NNModelFactory.create(NNModelFactory.create_args(config))

    @staticmethod
    def _text_config(**overrides):
        return dict(vocab_size=32, hidden_size=16, num_attention_heads=2, intermediate_size=24,
                    max_position_embeddings=24, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
                    **overrides)

    @staticmethod
    def _assert_split(full, front, rear):
        whole = dict(full.named_parameters())
        front_params, rear_params = dict(front.named_parameters()), dict(rear.named_parameters())
        assert front.state_dict().keys().isdisjoint(rear.state_dict())
        assert front.state_dict().keys() | rear.state_dict().keys() == full.state_dict().keys()
        assert all(whole[name] is parameter for name, parameter in (front_params | rear_params).items())

    @pytest.mark.parametrize("name", ["sfl_tiny_bert", "sfl_distilroberta"])
    def test_checkpoint_parity_and_lora_update(self, name, tmp_path):
        hf = pytest.importorskip("transformers")
        if name == "sfl_tiny_bert":
            reference_type, config_type, pad_id = hf.BertForSequenceClassification, hf.BertConfig, 0
            custom = self._text_config(num_hidden_layers=2, type_vocab_size=2)
            token_types = torch.tensor([[0, 0, 1, 1, 0], [0, 1, 0, 0, 0]])
        else:
            reference_type, config_type, pad_id = hf.RobertaForSequenceClassification, hf.RobertaConfig, 1
            custom = self._text_config(num_hidden_layers=6, type_vocab_size=1)
            token_types = None
        config = config_type(num_labels=5, pad_token_id=pad_id, **custom)
        config._attn_implementation = "eager"
        reference = reference_type(config).eval()
        reference.save_pretrained(tmp_path)
        common = dict(checkpoint_path=str(tmp_path), local_files_only=True)
        dense = self._build(self._model_args(name, **common)).eval()
        lora_config = self._model_args(f"{name}_lora", front_rank=3, rear_rank=2, **common)
        lora = self._build(lora_config).eval()
        inputs = dict(
            input_ids=torch.tensor([[2, 7, 5, 3, pad_id], [2, 4, pad_id, pad_id, pad_id]]),
            attention_mask=torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]]),
        )
        if token_types is not None:
            inputs["token_type_ids"] = token_types

        with torch.no_grad():
            expected = reference(**inputs).logits
            for model in (dense, lora):
                front, rear = model.split()
                self._assert_split(model, front, rear)
                cut = front(inputs)
                assert cut.hidden_states.shape == (2, 5, 16)
                torch.testing.assert_close(cut.attention_mask, inputs["attention_mask"])
                torch.testing.assert_close(model(**inputs), expected)
                torch.testing.assert_close(rear(cut), expected)

        front, rear = lora.split()
        for part, view in (("front", front), ("rear", rear)):
            independent = self._build({**lora_config, "part": part})
            torch.testing.assert_close(independent.state_dict(), view.state_dict(), rtol=0, atol=0)
        trainable = {name for name, p in lora.named_parameters() if p.requires_grad}
        assert {p.size(0) for n, p in front.named_parameters() if n.endswith("lora_A")} == {3}
        assert {p.size(0) for n, p in rear.named_parameters() if n.endswith("lora_A")} == {2}
        assert trainable and all(".lora_" in name or name.startswith("rear.head.") for name in trainable)
        params = dict(lora.named_parameters())
        before = {name: p.detach().clone() for name, p in params.items()}
        optimizer = torch.optim.SGD((params[name] for name in trainable), lr=0.1)
        lora.train()
        cut = front(inputs)
        cut.hidden_states.retain_grad()
        loss = torch.nn.functional.cross_entropy(rear(cut), torch.tensor([1, 3]))
        loss.backward()
        assert torch.count_nonzero(cut.hidden_states.grad)
        assert all((p.grad is not None) == (name in trainable) for name, p in params.items())
        optimizer.step()
        changed = {name for name, p in params.items() if not torch.equal(p, before[name])}
        assert changed <= trainable
        assert any(name.startswith("front.") and name.endswith("lora_B") for name in changed)
        assert any(name.startswith("rear.head.") for name in changed)

    def test_mlp_presets_and_independent_parts(self):
        base = self._build(self._model_args("sfl_mlp"))
        lora_config = self._model_args("sfl_mlp_lora", front_rank=0, rear_rank=4)
        lora = self._build(lora_config)
        front, rear = lora.split("fc1")
        self._assert_split(lora, front, rear)
        assert not any(parameter.requires_grad for parameter in front.parameters())
        inputs = torch.randn(3, 1, 28, 28)
        independent_front = self._build({**lora_config, "part": "front"})
        independent_rear = self._build({**lora_config, "part": "rear"})
        torch.testing.assert_close(front(inputs), independent_front(inputs))
        torch.testing.assert_close(lora(inputs), independent_rear(independent_front(inputs)))
        torch.testing.assert_close(lora(inputs), base(inputs))

    @pytest.mark.parametrize("front_rank", [0, 2])
    def test_grouped_multilabel_round(self, tmp_path, front_rank):
        hf = pytest.importorskip("transformers")
        from entries.app.sfl_entry import SampleAppEntry

        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        vocab = checkpoint / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nfix\npython\narray\n", encoding="utf-8")
        hf.BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(checkpoint)
        config = hf.BertConfig(num_labels=2, **self._text_config(num_hidden_layers=2))
        hf.BertForSequenceClassification(config).save_pretrained(checkpoint)
        (tmp_path / "posts.csv").write_text(
            "Id,OwnerUserId,CreationDate,Title,Body,Tags,split\n"
            "1,alice,2020-01-01,fix,python array,<python><numpy>,train\n"
            "2,alice,2020-01-01,fix,python,<python>,train\n"
            "3,bob,2020-01-02,fix,array,<numpy>,train\n"
            "4,bob,2020-01-03,fix,python,<python>,validation\n"
            "5,carol,2020-01-04,fix,array,<numpy>,test\n",
            encoding="utf-8",
        )
        app = SampleAppEntry()
        app.runner_yaml = {
            "general": {"training_rounds": 1, "device": "cpu"},
            "client_nodes": {"group": {"number": 2, "id_prefix": "client", "link_to": "server"}},
            "server_node": {"id": "server"},
            "strategy": {"strategy_name": "sfl", "role": "runner"},
        }
        common = {
            "data_loader": {"name": "stackoverflow", "root": str(tmp_path), "task_type": "nlp",
                            "batch_size": 2, "test_split": "validation", "num_workers": 0},
            "tokenizer": {"type": "bert", "use_hf_tokenizer": True, "pretrained": str(checkpoint), "max_len": 12},
            "nn_model": self._model_args("sfl_tiny_bert_lora", checkpoint_path=str(checkpoint),
                                         num_classes=2, front_rank=front_rank, rear_rank=2),
            "loss_func": {"type": "BCEWithLogitsLoss"},
            "optimizer": {"type": "SGD", "lr": 0.05},
            "training_logger": {"path": str(tmp_path / "logs")},
        }
        app.client_yaml = {**common, "role": "client", "trainer": {"trainer_type": "split_client"},
                           "strategy": {"strategy_name": "sfl", "role": "client"}}
        app.server_yaml = {**common, "role": "server", "trainer": {"trainer_type": "split_server"},
                           "strategy": {"strategy_name": "sfl", "role": "server"}}
        app.run(training_rounds=1)

        runner = app.fed_runner.runner_strategy
        assert runner.completed_round == 1
        assert sorted(row["n_examples"] for row in runner.train_rows) == [1, 2]
        for traffic in runner.traffic.values():
            assert traffic["activation_up"] > 0
            assert (traffic["cut_grad_down"] > 0) == (front_rank > 0)
            assert (traffic["adapter_up"] > 0) == (front_rank > 0)
        assert app.fed_runner.server_node.eval_results["label_format"] == "multilabel"
