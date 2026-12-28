"""Small saved records and the actual FedSS YAML combinations, without creating training nodes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from main_functions.sfl_frontier.camera_results import CameraExperiment
from tools.audit.readers import ReaderFactory, load_roles, read_run


ROOT = Path(__file__).resolve().parents[3]
SFL = ROOT / "src/test/sfl"
VISION = SFL / "vision/fp16/experiment"
ONE_SHOT = SFL / "one_shot/experiment/smoke"


@pytest.mark.parametrize("path,method,variant", [
    (ROOT / "icdcs_10h/experiment/001_fl_fedavg_k4_clean.yaml", "fedavg", "full"),
    (ROOT / "icdcs_10h/experiment/002_fl_fedit_k4_clean.yaml", "fedit", "r8"),
    (ROOT / "icdcs_10h/experiment/003_fl_ffa_lora_k4_clean.yaml", "ffa_lora", "r8"),
    (VISION / "smoke/v1.yaml", "splitfed", "v1_e2"),
    (VISION / "smoke/author.yaml", "splitfed", "author_e2"),
    (VISION / "smoke/v2.yaml", "splitfed", "v2_e2"),
    (VISION / "smoke/v1_randtopk_1pct.yaml", "randtopk", "v1_e2_1pct"),
    (VISION / "smoke/v1_randtopk_10pct.yaml", "randtopk", "v1_e2_10pct"),
    (VISION / "p6_smoke/splitlora_shared.yaml", "splitlora", "shared_e2_r8"),
    (VISION / "p6_smoke/splitlora_v1.yaml", "splitlora", "v1_e2_r8"),
    (VISION / "p6_smoke/local_loss_v1.yaml", "local_loss", "v1_e2"),
    (ONE_SHOT / "f_e2_fp16.yaml", "f", "e2_fp16_1view"),
    (ONE_SHOT / "r_jpeg_q90.yaml", "r", "jpeg_32_q90"),
])
def test_protocol_from_roles(path, method, variant):
    reader = ReaderFactory.create(load_roles(path))
    assert reader.identify() == (method, variant)


def _write(folder, experiment, rows):
    folder.mkdir(exist_ok=True)
    (folder / f"{experiment.stem}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _records(experiment, first, second=None, wire="fp16"):
    cfg, _ = CameraExperiment.load(experiment)
    clients = {"client.1": "client.amazon", "client.2": "client.webcam"}
    samples = dict(clients=clients, train_counts=dict.fromkeys(clients.values(), 1),
                   evaluation_ids=["a/1", "b/2"], evaluation_split=["val", "test"], evaluation_weights=[1, 1])
    rows = [dict(round=i, correct=[1, 0], nll=[0.01, 1.2],
                 traffic={client: dict(sent) for client in clients.values()})
            for i, sent in enumerate((first, second or first), 1)]
    rows[0].update(experiment=cfg.reference, run=experiment.stem, config_sha256=cfg.fingerprint, samples=samples,
                   precision=dict(wire_dtype=wire, amp_dtype="fp16", training_dtype="fp32"))
    return rows


@pytest.fixture
def sparse():
    exp = VISION / "smoke/v1_randtopk_10pct.yaml"
    return exp, _records(exp, dict(up=181, down=114, front_up=10, front_down=10, activation_up=163,
                                   index_up=59, label_up=8, cut_grad_down=104))


def test_no_double_charge_and_old_rounds_filename(tmp_path, sparse):
    exp, rows = sparse
    _write(tmp_path, exp, rows)
    run = read_run(tmp_path, exp)
    assert len(run.traffic) == 4
    assert [(e.activation_up, e.index_up, e.up, e.down) for e in run.traffic] == [(104, 59, 181, 114)] * 4
    rows[0].pop("precision")
    _write(tmp_path, exp, rows)
    (tmp_path / f"{exp.stem}.jsonl").rename(tmp_path / "rounds.jsonl")
    old = read_run(tmp_path)
    assert old.traffic == run.traffic
    assert old.training_dtype == old.wire_dtype == "unknown"


@pytest.mark.parametrize("mutate", [
    lambda rows: rows.pop(),
    lambda rows: rows[1].update(round=3),
    lambda rows: rows[0].update(config_sha256="different"),
    lambda rows: rows[0]["precision"].update(wire_dtype="fp32"),
    lambda rows: rows[0]["samples"].update(evaluation_ids=["a", "a"]),
    lambda rows: rows[0]["samples"].update(evaluation_weights=[1, 0]),
    lambda rows: rows[0]["samples"]["clients"].update({"client.2": "client.amazon"}),
    lambda rows: rows[1].update(correct=[0, 2]),
    lambda rows: rows[1].update(nll=[0, float("nan")]),
    lambda rows: rows[1]["traffic"].pop("client.amazon"),
    lambda rows: rows[1]["traffic"]["client.amazon"].update(up=1),
    lambda rows: rows[1]["traffic"]["client.amazon"].update(label_up=True),
    lambda rows: rows[1]["traffic"]["client.amazon"].update(index_up=200),
])
def test_reject_incomplete_or_corrupt_records(tmp_path, sparse, mutate):
    exp, rows = sparse
    mutate(rows)
    _write(tmp_path, exp, rows)
    with pytest.raises(ValueError):
        read_run(tmp_path, exp)


def test_reject_stale_snapshot_and_protocol(tmp_path, sparse):
    exp, rows = sparse
    _write(tmp_path, exp, rows)
    roles = load_roles(exp)
    snapshot = tmp_path / f"{exp.stem}.resolved.json"
    roles["runner"]["strategy"]["rear_mode"] = "shared"
    snapshot.write_text(json.dumps(roles), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        read_run(tmp_path, exp)
    snapshot.write_text(json.dumps(load_roles(exp)), encoding="utf-8")
    (tmp_path / "protocol.json").write_text(json.dumps({"rear_mode": "shared"}), encoding="utf-8")
    with pytest.raises(ValueError, match="rear_mode"):
        read_run(tmp_path, exp)


def _charge(n, cached):
    return dict(samples=n, encoded_bytes=100 * n, payload_bytes=80 * n, label_bytes=8 * n,
                logical_upload_bytes=108 * n, executed_upload_bytes=108 * (n - cached), cached_samples=cached)


@pytest.fixture
def raw():
    exp = ONE_SHOT / "r_jpeg_q90.yaml"
    first = dict(up=108, down=0, feature_up=0, label_up=8, image_up=100)
    rows = _records(exp, first, dict.fromkeys(first, 0), "uint8")
    clients = rows[0]["samples"]["clients"]
    ledger = [dict(epoch=0, client=node, kind=kind, bytes=n, direction="up")
              for node in clients for kind, n in (("label", 8), ("sample", 100))]
    protocol = dict(training_mode="one_shot", progress_unit="server_epoch", server_epochs=2, upload_rounds=1,
                    upload=load_roles(exp)["client_yaml"]["upload"], training_ledger=ledger, by_split={
                        "train": {"client.amazon": _charge(1, 1), "client.webcam": _charge(1, 0)},
                        "val": {"client.amazon": _charge(1, 0), "client.webcam": _charge(0, 0)},
                        "test": {"client.amazon": _charge(0, 0), "client.webcam": _charge(1, 0)},
                    })
    return exp, rows, protocol


def test_one_shot_ledger_and_cache_separation(tmp_path, raw):
    exp, rows, protocol = raw
    _write(tmp_path, exp, rows)
    (tmp_path / f"{exp.stem}.protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    run = read_run(tmp_path, exp)
    assert len(run.traffic) == 2
    assert {e.epoch for e in run.traffic} == {0}
    assert sum(e.up for e in run.traffic) == 216
    assert sum(e.executed_up for e in run.traffic) == 108
    assert sum(e.val_up for e in run.traffic) == sum(e.test_up for e in run.traffic) == 108


@pytest.mark.parametrize("mutate", [
    lambda rows, protocol: protocol.clear(),
    lambda rows, protocol: protocol["training_ledger"][0].update(bytes=0),
    lambda rows, protocol: protocol["by_split"]["train"]["client.amazon"].update(cached_samples=0),
    lambda rows, protocol: rows[1]["traffic"]["client.amazon"].update(up=108),
    lambda rows, protocol: rows[0]["traffic"]["client.amazon"].update(image_up=108),
])
def test_reject_one_shot_mismatch(tmp_path, raw, mutate):
    exp, rows, protocol = raw
    mutate(rows, protocol)
    _write(tmp_path, exp, rows)
    (tmp_path / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError):
        read_run(tmp_path, exp)
