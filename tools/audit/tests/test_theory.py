"""Verify the independent communication equations against FLEX and saved experiment YAMLs."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.audit.theory import grid, predict
from tools.audit.theory.communication_model import _FRONTS


ROOT = Path(__file__).resolve().parents[3]


def test_grid_office_home():
    rows, crossings = grid({})
    assert len(rows) == 40 and len(crossings) == 40
    table = {(r["method"], r["ratio"]): r for r in rows if r["clients"] == 4}
    for method, width in (("fedavg", 4682914), ("fedit", 462978), ("ffa_lora", 324738),
                          ("splitfed", 118160), ("splitlora", 29696), ("local_loss", 122450)):
        assert table[method, None]["sync_each_way_bytes"] == 4 * width
    assert table["local_loss", None]["grad_down"] == 0
    assert table["splitfed", None]["grad_down"] == 2080 * 50176
    assert table["f", None]["total_bytes"] == 2080 * (50176 + 8)
    assert table["r", None]["total_bytes"] is None
    assert table["r", None]["status"] == "encoded_size_required"
    top = table["randtopk", 0.1]
    assert top["index_up"] == 2080 * 4705
    assert top["up_bytes"] == 4 * 118160 + 2080 * (5018 + 4705 + 8)
    assert top["down_bytes"] == 4 * 118160 + 2080 * 5018
    assert table["randtopk", 0.01]["index_up"] == 2080 * 471
    limits = {r["reference"]: r for r in crossings if r["ratio"] == 0.1 and r["clients"] == 128}
    assert limits["fedit"]["critical_clients"] == pytest.approx(44.48422)
    assert limits["ffa_lora"]["critical_clients"] == pytest.approx(74.25263)
    assert limits["ffa_lora"]["max_round_ratio"] == pytest.approx(1.36447)


def test_grid_limits():
    rows, crossings = grid(dict(clients=[1], n_train=33, cuts=["E2", "E3"], image_size=32,
                                ratios=[1], local_epochs=3, views=2))
    assert sum(row["method"] == "fedavg" for row in rows) == 1
    table = {r["method"]: r for r in rows if r["cut"] == "E2"}
    assert table["f"]["total_bytes"] == 33 * (2 * 1024 + 8)
    assert table["splitfed"]["total_bytes"] == 33 * 3 * (1024 + 1024 + 8)
    assert table["randtopk"]["index_up"] == 0
    assert table["randtopk"]["total_bytes"] == table["splitfed"]["total_bytes"]
    dense_e3 = [r for r in crossings if r["method"] == "splitfed" and r["cut"] == "E3"]
    assert all(r["critical_clients"] is None and r["status"] == "no_positive_crossover" for r in dense_e3)


@pytest.mark.parametrize("config", [
    {"clients": [0]}, {"clients": [4, 4]}, {"ratios": [1.1]}, {"ratios": [float("nan")]},
    {"n_train": 1}, {"cuts": ["E6"]}, {"cuts": "E2"}, {"local_epochs": False}, {"rank": 0},
])
def test_invalid_grid(config):
    with pytest.raises(ValueError):
        grid(config)


@pytest.mark.parametrize("method,relative,expected", [
    ("fedavg", "fl_baseline/fp16/experiment/office_home_mc/clean/full/lr0.001/seed1.yaml", 8 * 4682914),
    ("fedit", "fl_baseline/fp16/experiment/office_home_mc/clean/lora-r8/lr0.001/seed1.yaml", 8 * 462978),
    ("ffa_lora", "fl_baseline/fp16/experiment/office_home_mc/clean/ffa-lora-r8/lr0.001/seed1.yaml", 8 * 324738),
    ("splitfed", "vision/fp16/experiment/smoke/v1.yaml", 4 * 118160 + 48 * 2056),
    ("randtopk", "vision/fp16/experiment/smoke/v1_randtopk_1pct.yaml", 4 * 118160 + 48 * (6 * 4 + 7 + 8)),
    ("splitlora", "vision/fp16/experiment/p6_smoke/splitlora_v1.yaml", 4 * 29696 + 48 * 2056),
    ("local_loss", "vision/fp16/experiment/p6_smoke/local_loss_v1.yaml", 4 * (118160 + 198) + 48 * 1032),
    ("f", "one_shot/experiment/smoke/f_e2_fp16.yaml", 48 * 1032),
    ("r", "one_shot/experiment/smoke/r_jpeg_q90.yaml", None),
])
def test_predict_from_yaml(monkeypatch, method, relative, expected):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    from tools.audit.readers.reader_factory import load_roles

    roles = load_roles(ROOT / "src/test/sfl" / relative)
    official = "office_home" in relative
    run = SimpleNamespace(roles=roles, method=method, clients=4 if official else 2, n_train=2080 if official else 48)
    result = predict(run)
    if expected is None:
        assert result is None
    else:
        assert result.total_bytes == expected
        assert result.per_sample_bytes == expected / run.n_train
    roles["runner"]["strategy"].pop("wire_dtype", None)
    assert predict(run) is None


def test_profiles_match_flex_backbone(monkeypatch):
    # A single random, untrained factory instance verifies all five model prefixes.
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    from flex.ml_models.nn_model_factory import NNModelFactory

    config = dict(name="sfl_mobilenetv2", cut_entry="E5", part="front", backbone_seed=1,
                  front_trainable=True, pretrained=False, num_classes=65)
    model = NNModelFactory.create(NNModelFactory.create_args(config)).eval()
    assert set(model.ENTRIES) == set(_FRONTS)
    # Meta tensors check the stride and pooling at every cut without a training
    # pass or allocating real batches of images and intermediate activations.
    model.to("meta")
    activation = torch.empty(1, 3, 224, 224, device="meta")
    sizes = {}
    for index, layer in enumerate(model.front):
        activation = layer(activation)
        sizes[index] = activation.numel()
    for cut, index in model.ENTRIES.items():
        prefix = model.front[:index + 1]
        profile = _FRONTS[cut]
        assert sizes[index] == profile.elements(224)
        assert sum(t.numel() * (2 if t.is_floating_point() else t.element_size())
                   for t in prefix.state_dict().values()) == profile.dense_bytes
        adapters = [m for m in prefix.modules() if isinstance(m, torch.nn.Conv2d)
                    and m.groups == 1 and m.kernel_size == (1, 1)]
        assert sum(m.in_channels for m in adapters) == profile.factor_a
        assert sum(m.out_channels for m in adapters) == profile.factor_b
