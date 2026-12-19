"""Offline integration using the nine official combinations and deterministic saved predictions."""
from __future__ import annotations

import csv
import json
import pytest
import yaml

from main_functions.sfl_frontier.camera_results import CameraExperiment
from tools.audit.analyze import main
from tools.audit.config import METHODS, REPO
from tools.audit.readers import load_roles


def _paths():
    pack = REPO / "icdcs_10h/experiment"
    test = REPO / "src/test/sfl"
    paths = [next(pack.glob(f"{i:03}_*.yaml")) for i in range(1, 6)]
    paths += [next((test / "vision/fp16/experiment/p6").glob(f"{name}_v1_e2_clean_k4_*.yaml"))
              for name in ("splitlora", "local_loss")]
    paths += [next((test / "one_shot/experiment/office_home_mc").glob(f"{name}_*_clean_k4_*.yaml"))
              for name in ("f", "r")]
    return dict(zip(METHODS, paths))


def _counts(method):
    # One training example per client. Independent E2 tensor sizes, from the official model profiles.
    if method in METHODS[:3]:
        size = {"fedavg": 4682914, "fedit": 462978, "ffa_lora": 324738}[method]
        return dict(up=size, down=size)
    if method in ("f", "r"):
        size = 50176 if method == "f" else 4001
        return dict(up=size + 8, down=0, label_up=8, feature_up=size if method == "f" else 0,
                    image_up=size if method == "r" else 0)
    front = {"splitlora": 29696, "local_loss": 122450}.get(method, 118160)
    values, index = (5018, 4705) if method == "randtopk" else (50176, 0)
    grad = 0 if method == "local_loss" else values
    return dict(up=front + values + index + 8, down=front + grad, front_up=front, front_down=front,
                activation_up=values + index, index_up=index, label_up=8, cut_grad_down=grad)


def _save(root, method, path, *, reverse=False, bad_id=False, byte_error=False):
    cfg, _ = CameraExperiment.load(path)
    folder = root / path.stem
    folder.mkdir(parents=True)
    clients = {f"client.{i}": f"client.domain{i}" for i in range(4)}
    ids = [f"domain{i}/class/{s}.jpg" for s in ("val", "test") for i in range(4)]
    if bad_id:
        ids[-1] += ".changed"
    order = slice(None, None, -1 if reverse else 1)
    samples = dict(clients=clients, train_counts=dict.fromkeys(clients.values(), 1), evaluation_ids=ids[order],
                   evaluation_split=(["val"] * 4 + ["test"] * 4)[order],
                   evaluation_weights=([1, 1, 1, 2, 1, 1, 1, 3])[order])
    charges = _counts(method)
    if byte_error:
        charges["up"] += 1
    once = method in ("f", "r")
    if once:
        size = charges["up"]
        charge = dict(samples=1, encoded_bytes=size - 8, payload_bytes=size - 8, label_bytes=8,
                      cached_samples=1, logical_upload_bytes=size, executed_upload_bytes=0)
        protocol = dict(training_mode="one_shot", progress_unit="server_epoch", upload_rounds=1,
                        server_epochs=cfg.rounds, upload=load_roles(path)["server_yaml"]["upload"],
                        by_split={s: dict.fromkeys(clients.values(), charge) for s in ("train", "val", "test")})
        (folder / f"{path.stem}.protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    lines = []
    for epoch in range(1, cfg.rounds + 1):
        fields = dict.fromkeys(charges, 0) if once and epoch > 1 else charges
        # Final test accuracy is perfect, but only epoch 2 maximizes validation.
        correct = [1, 1, 1, int(epoch == 2), 1, 0, 0, int(epoch > 1)]
        if epoch == cfg.rounds:
            correct[-4:] = [1] * 4
        row = dict(round=epoch, correct=correct[order], nll=[0.5] * 8,
                   traffic=dict.fromkeys(clients.values(), fields))
        if epoch == 1:
            row.update(samples=samples, experiment=cfg.reference, run=path.stem, config_sha256=cfg.fingerprint,
                       precision=dict(training_dtype="fp16", amp_dtype="fp16",
                                      wire_dtype="uint8" if method == "r" else "fp16"))
        lines.append(json.dumps(row))
    (folder / f"{path.stem}.jsonl").write_text("\n".join(lines), encoding="utf-8")
    return folder


def _audit(tmp_path, *args, **settings):
    cfg = dict(inputs=["results"], targets={"clean": [0.9]}, budgets_kib_per_sample=[1, 100000],
               comparisons=[["fedit", "randtopk"]])
    cfg.update(settings)
    path = tmp_path / "audit.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return main(["--config", str(path), "--output", str(tmp_path / "report"), *args])


def _table(tmp_path, name):
    with (tmp_path / "report" / (name + ".csv")).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def test_nine_baselines_selection_and_exact_accounting(tmp_path):
    for index, (method, path) in enumerate(_paths().items()):
        _save(tmp_path / "results", method, path, reverse=index % 2 == 1)
    assert _audit(tmp_path, methods=list(METHODS), seeds=[1], cuts=["E2"], ratios=[0.1]) == 0
    summary = _table(tmp_path, "summary")
    assert len(summary) == 9 and {r["selected_epoch"] for r in summary} == {"2"}
    assert all(float(r["test_accuracy"]) == pytest.approx(4 / 6) for r in summary)
    assert all(float(r["worst_domain_accuracy"]) == 0 for r in summary)
    assert {r["last_test_accuracy"] for r in summary} == {"1.0"}
    assert not _table(tmp_path, "integrity")
    assert len(_table(tmp_path, "domains")) == 9 * 8 * 60
    events = _table(tmp_path, "traffic")
    assert len(events) == 7 * 4 * 60 + 2 * 4
    assert all(row["epoch"] == "0" and row["executed_up"] == "0" and int(row["up"]) > 0
               for row in events if row["method"] in ("f", "r"))
    first = next(r for r in events if r["method"] == "randtopk")
    assert int(first["activation_up"]) == 5018 and int(first["index_up"]) == 4705
    assert int(first["up"]) == 118160 + 5018 + 4705 + 8
    for method in ("f", "r"):
        rows = [r for r in _table(tmp_path, "rounds") if r["method"] == method]
        assert len({r["kib_per_sample"] for r in rows}) == 1
        assert all(r["up_bytes"] == "0" for r in rows[1:])
    assert {r["status"] for r in _table(tmp_path, "comparisons")} == {"over_budget", "exploratory"}
    assert len(_table(tmp_path, "target_comparisons")) == 8
    assert all(r["status"] == "compared" for r in _table(tmp_path, "target_comparisons"))


@pytest.mark.parametrize("error", ["duplicate_seed", "missing_seed", "unpaired_samples", "theory_mismatch"])
def test_invalid_data_excluded_from_frontier(tmp_path, error):
    paths = _paths()
    root = tmp_path / "results"
    _save(root, "fedit", paths["fedit"], byte_error=error == "theory_mismatch")
    if error == "unpaired_samples":
        _save(root, "fedavg", paths["fedavg"], bad_id=True)
    if error == "duplicate_seed":
        _save(root / "copy", "fedit", paths["fedit"])
    assert _audit(tmp_path, seeds=[1, 2] if error == "missing_seed" else [1]) == 1
    assert error in {r["status"] for r in _table(tmp_path, "integrity")}
    assert {r["status"] for r in _table(tmp_path, "runs")} == {error}
    for table in ("budgets", "summary", "rounds", "domains", "traffic"):
        assert not _table(tmp_path, table)


def test_reports_keep_only_comparable_runs(tmp_path):
    paths = _paths()
    root = tmp_path / "results"
    _save(root, "fedit", paths["fedit"], byte_error=True)
    _save(root, "fedavg", paths["fedavg"])
    assert _audit(tmp_path, seeds=[1]) == 1
    runs = _table(tmp_path, "runs")
    assert {r["method"]: r["status"] for r in runs} == {"fedavg": "eligible", "fedit": "theory_mismatch"}
    for table, count in (("summary", 1), ("rounds", 60), ("domains", 480), ("traffic", 240)):
        rows = _table(tmp_path, table)
        assert len(rows) == count
        assert {r["method"] for r in rows} == {"fedavg"}


def test_skipped_steps_are_visible_without_rejecting_or_imputing_old_runs(tmp_path):
    paths = _paths()
    _save(tmp_path / "results", "fedavg", paths["fedavg"])
    folder = _save(tmp_path / "results", "splitfed", paths["splitfed"])
    path = folder / f"{folder.name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["optimizer_steps"] = dict(front=dict(planned=4, completed=4, zero_update_clients=0),
                                      rear=dict(planned=1, completed=int(row["round"] != 2)))
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert _audit(tmp_path, seeds=[1]) == 0
    runs = {r["method"]: r for r in _table(tmp_path, "runs")}
    assert runs["fedavg"]["rear_steps_skipped"] == ""
    assert runs["splitfed"]["rear_steps_skipped"] == "1"
    assert runs["splitfed"]["rear_steps_completed"] == "59"
    assert runs["splitfed"]["front_steps_completed"] == "240"
    assert [r["epoch"] for r in _table(tmp_path, "rounds") if r["rear_steps_skipped"] == "1"] == ["2"]
    assert [(r["severity"], r["status"]) for r in _table(tmp_path, "integrity")] == [
        ("warning", "optimizer_steps_skipped")]


def test_theory_tsv_and_safety(tmp_path):
    assert _audit(tmp_path, "--theory-only", "--format", "tsv") == 0
    table = tmp_path / "report/theory.tsv"
    original = table.read_bytes()
    assert len(original.splitlines()) == 41 and b"\t" in original
    assert len(list(table.parent.iterdir())) == 2
    assert _audit(tmp_path, "--theory-only", "--format", "tsv") == 2
    assert original == table.read_bytes()
    assert main(["--theory-only", "--output", str(REPO / "tools/audit")]) == 2


def test_missing_input_and_legacy_never_marked_complete(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    (root / "record.json").write_text("{}", encoding="utf-8")
    assert _audit(tmp_path, inputs=["absent", "results"]) == 1
    assert {r["status"] for r in _table(tmp_path, "integrity")} >= {"invalid_run", "missing_root", "no_data"}


def test_queue_mapping_and_partial_coverage(tmp_path):
    path = _paths()["randtopk"]
    folder = _save(tmp_path / "results", "randtopk", path)
    queue = tmp_path / "jobs.csv"
    with queue.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["yaml", "result"])
        writer.writerow([path, f"{folder.name}/{path.stem}.jsonl"])
    assert _audit(tmp_path, inputs=[dict(path="results", queue="jobs.csv")],
                  ratios=[0.1, 0.01], methods=["randtopk"]) == 1
    assert _table(tmp_path, "integrity")[0]["status"] == "missing_ratios"
    assert {r["coverage"] for r in _table(tmp_path, "budgets")} == {"partial"}


def test_explicit_yaml_after_move_and_csv_warning(tmp_path):
    path = _paths()["fedit"]
    folder = _save(tmp_path / "results", "fedit", path)
    (folder / "log.csv").write_text("round,accuracy,average_loss\n0,1,0\n", encoding="utf-8")
    assert _audit(tmp_path, inputs=[dict(path=str(folder), experiment=str(path))]) == 0
    assert _table(tmp_path, "runs")[0]["csv_check"] == "length_mismatch"
    assert _table(tmp_path, "integrity")[0]["severity"] == "warning"


@pytest.mark.parametrize("wrong", [dict(seeds=[1, 1]), dict(consecutive=0), dict(bootstrap=1),
                                   dict(traning_dtype="fp16"), dict(ratios=[0]), dict(targets={"*": [50]})])
def test_malformed_settings_do_not_create_reports(tmp_path, wrong):
    assert _audit(tmp_path, **wrong) == 2
    assert not (tmp_path / "report").exists()
