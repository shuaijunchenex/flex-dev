"""Shared payload and per-round accounting tests, independent of any dataset."""
from types import SimpleNamespace

import pytest
import torch

from flex.fed_strategy.runner_strategy_impl._fedavg_metered_runner_strategy import FedAvgMeteredRunnerStrategy
from flex.fed_strategy.strategy_args import StrategyArgs
from flex.ml_utils.communication import ByteMeter, TensorWire, state_bytes, tensor_bytes
from flex.ml_utils.training_utils import TrainingUtils


def test_fp16_wire_preserves_master_integer_and_excluded_state():
    original = torch.tensor([0.00001, 0.1234567, -2.22222])
    state = {"weight": original.clone(), "bn": torch.tensor(70001), "excluded": torch.tensor(0.12345),
             "empty": torch.empty(0)}
    keys = ["weight", "bn", "empty"]
    wire = TensorWire("fp16")
    received = wire.roundtrip_state(state, keys)
    assert wire.encode(original).dtype == torch.float16
    assert wire.state_bytes(state, keys) == tensor_bytes([wire.encode(state[k]) for k in keys]) == 14
    assert torch.equal(state["weight"], original) and not torch.equal(received["weight"], original)
    assert torch.equal(received["weight"], original.half().float())
    assert received["excluded"] is state["excluded"] and received["bn"].item() == 70001
    assert received["bn"].dtype == torch.int64
    assert TensorWire().state_bytes(state) == state_bytes(state)
    with pytest.raises(ValueError, match="wire_dtype"):
        TensorWire("auto")


def test_explicit_fp16_is_independent_of_legacy_auto_amp(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert TrainingUtils.resolve_amp_dtype("cuda:0") == torch.bfloat16
    assert TrainingUtils.resolve_amp_dtype("cuda:0", "fp16") == torch.float16
    assert TrainingUtils.resolve_amp_dtype(torch.device("cpu"), "fp16") is None
    with pytest.raises(ValueError, match="amp_dtype"):
        TrainingUtils.resolve_amp_dtype("cuda", "bad")


def test_dtype_and_fixed_width_are_distinct_and_do_not_change_the_payload():
    state = {"a": torch.zeros(3), "b": torch.zeros(4, dtype=torch.bfloat16),
             "count": torch.zeros((), dtype=torch.int64)}
    assert tensor_bytes([state, (state["b"], None)]) == 36
    assert state_bytes(state) == state_bytes(state, bytes_per_value="actual") == 28
    assert state_bytes(state, ["a", "count"]) == 20
    assert state_bytes(state, bytes_per_value=2) == 16
    assert state_bytes(state, ["a", "count"], bytes_per_value="1") == 4
    assert state["a"].dtype == torch.float32
    with pytest.raises(KeyError):
        state_bytes(state, ["unexpected"])


@pytest.mark.parametrize("width", [0, -1, 1.5, "fp16", True])
def test_invalid_width_is_not_silently_truncated(width):
    with pytest.raises(ValueError):
        state_bytes({}, bytes_per_value=width)


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_all_ledger_inputs_reject_invalid_sizes_without_partial_writes(bad):
    meter = ByteMeter()
    with pytest.raises(ValueError):
        meter.add("a", "up", "sample", bad)
    with pytest.raises(ValueError):
        meter.record_round("a", 1, up={"label": 4}, down={"grad": bad})
    with pytest.raises(ValueError):
        ByteMeter.from_dict([dict(client="a", direction="up", kind="sync", epoch=1, bytes=bad)])
    assert meter.to_dict() == []


def test_breakdown_roundtrip_and_invalid_record_is_atomic():
    meter = ByteMeter()
    totals = meter.record_round("a", 1, up={"activation": 16, "label": 4}, down={"grad": 8})
    assert totals == {"up": 20, "down": 8}
    meter.record_round("b", 2, up={"sync": 5}, down={"sync": 5})
    restored = ByteMeter.from_dict(meter.to_dict())
    assert restored.total() == 38
    assert restored.mean_by_kind(2, upto_epoch=1) == {"activation": 8, "label": 2, "grad": 4}
    with pytest.raises(ValueError):
        meter.record_round("b", 3, up={"label": 16}, down={"grad": -1})
    assert restored.to_dict() == meter.to_dict()


@pytest.mark.parametrize("width, expected", [(None, 12), ("actual", 24), (1, 6)])
def test_fedavg_uses_the_shared_ledger_without_changing_round_listener_schema(width, expected):
    model = torch.nn.Linear(3, 2)
    client = SimpleNamespace(node_id="a", set_server_node=lambda server: None)
    server = SimpleNamespace(node_var=SimpleNamespace(model=model), set_client_nodes=lambda clients: None)
    config = dict(role="runner", strategy_name="fedavg_metered", fixed_keys=["bias"])
    if width is not None:
        config["bytes_per_value"] = width
    runner = FedAvgMeteredRunnerStrategy(None, StrategyArgs(config), [client], server)
    observed = []
    runner.round_listeners.append(lambda idx, row, strategy: observed.append((idx, row)))
    runner._on_round_end(0, [client], [{"updated_weights": model.state_dict()}])
    assert observed == [(0, {"a": {"up": expected, "down": expected}})]
    assert runner.byte_meter.total(upto_epoch=0) == 0
    assert runner.byte_meter.total("a", kind="sync", upto_epoch=1) == 2 * expected
