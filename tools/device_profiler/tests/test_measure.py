"""Exercise the standalone profiler using tiny local commands and isolated sensors."""
import csv
import json
from types import SimpleNamespace
import sys

import pytest
import yaml

from tools.device_profiler.measure import main, _environment
from tools.device_profiler.reporting import report_run, write_tables
from tools.device_profiler.settings import HERE, Settings


def _config(root, **params):
    path = root / "measure.yaml"
    data = dict(sensor={"name": "none"}, idle_s=0, interval_s=.02, max_gap_s=.5)
    data.update(params)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _execute(root, script, **params):
    return main(["--config", str(_config(root, **params)), "--output", str(root / "out"),
                 "--command", sys.executable, "-B", "-c", script])


@pytest.mark.parametrize("entry", ["cpu", "nvidia", "orin", "pi", "a6000_4", "a6000_8"])
def test_packaged_settings(entry):
    settings = Settings.load(HERE / f"configs/{entry}.yaml")
    if entry == "cpu":
        assert settings.jobs(None)[0][1].is_file()
    elif entry.startswith("a6000"):
        assert len(settings.sensor["devices"]) == int(entry[-1])


def test_office_home_batch_resolves_the_current_nine_methods(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE.parents[1] / "src"))
    from tools.audit.readers import ReaderFactory, load_roles
    from tools.audit.config import METHODS

    cfg = Settings.load(HERE / "configs/office_home_k4.yaml")
    methods = []
    for _, path in cfg.jobs(None):
        roles = load_roles(path)
        method, variant = ReaderFactory.create(roles).identify()
        methods.append((method, variant))
        runner = roles["runner"]
        assert sum(c["number"] for c in runner["client_nodes"].values()) == 4
        assert runner["general"]["training_rounds"] == 60 and runner["general"]["seed"] == 1
        assert runner["strategy"]["wire_dtype"] == ("uint8" if method == "r" else "fp16")
        server = roles["server_yaml"]
        assert server["optimizer"]["lr"] == .001
        assert server["data_loader"]["catalog"] == "office_home"
        assert server["data_loader"]["condition"] == "clean"
    assert len(set(methods)) == 10 and {m for m, _ in methods} == set(METHODS)
    assert {v for m, v in methods if m == "randtopk"} == {"v1_e2_1pct", "v1_e2_10pct"}


def test_command_with_external_power_and_idle_subtraction(tmp_path):
    power = tmp_path / "power1_input"
    power.write_text("2500000", encoding="ascii")
    rc = _execute(tmp_path, "import time; time.sleep(.25)", idle_s=.1,
                  sensor={"name": "sysfs", "scale": 1e-6, "path": str(power)})
    assert rc == 0
    folder = tmp_path / "out/job001/rep01"
    result = json.loads((folder / "record.json").read_text())
    row = result["summary"]
    assert row["wall_s"] >= .25 and row["avg_power_w"] == pytest.approx(2.5)
    assert row["net_energy_j"] == pytest.approx(0, abs=1e-9)
    assert row["energy_j"] == pytest.approx(2.5 * row["wall_s"])
    assert row["tree_peak_rss_bytes"] > 0
    assert row["peak_allocated_bytes"] is None
    assert {r["name"] for r in _read_table(folder / "phases.csv")} == {"process", "idle_before", "idle_after"}
    assert _read_table(folder / "power.csv")
    assert _read_table(folder / "resources.csv")


def test_no_meter_repeats_exclude_warmup_and_cannot_overwrite(tmp_path):
    assert _execute(tmp_path, "pass", warmups=1, repeats=2) == 0
    folder = tmp_path / "out"
    rows = _read_table(folder / "device_table.csv")
    assert len(rows) == 3 and all(not row["energy_j"] for row in rows)
    assert all(row["quality"] == "no_sensor" for row in rows)
    summary, = _read_table(folder / "summary.csv")
    assert summary["runs"] == "2" and summary["energy_j_n"] == "0"
    assert float(summary["wall_s_median"]) > 0 and float(summary["wall_s_iqr"]) >= 0
    assert _execute(tmp_path, "pass") == 2
    assert _read_table(folder / "device_table.csv") == rows


def test_flagged_runs_keep_diagnostics_but_do_not_bias_any_median(tmp_path):
    trace = [dict(t_s=t, power_w=w, error=None) for t, w in enumerate((1, 1, 10, 10, 3, 3))]
    events = [dict(name=name, start_s=t, end_s=t + 1)
              for name, t in (("idle_before", 0), ("process", 2), ("idle_after", 4))]
    settings = SimpleNamespace(sensor={"name": "sysfs"}, idle_s=1, max_gap_s=1, max_drift_fraction=.1)
    capture = SimpleNamespace(folder=tmp_path, traces={"meter": trace}, settings=settings,
                              peak_rss=100, events=events)
    flagged = report_run(capture, {}, dict(job=1, kind="command", warmup=False), 0)["summary"]
    assert flagged["quality"] == "idle_drift" and flagged["energy_j"] == 10
    clean = dict(flagged, quality="ok", energy_j=20, wall_s=4, net_energy_j=12)
    write_tables(tmp_path, [flagged, clean, dict(flagged, job=2)])
    assert len(_read_table(tmp_path / "device_table.csv")) == 3
    mixed, rejected = _read_table(tmp_path / "summary.csv")
    assert mixed["runs"] == "2" and mixed["flagged_runs"] == mixed["usable_runs"] == "1"
    assert mixed["energy_j_n"] == mixed["wall_s_n"] == "1"
    assert float(mixed["energy_j_median"]) == 20 and float(mixed["wall_s_median"]) == 4
    assert not mixed["energy_j_iqr"]
    assert rejected["flagged_runs"] == "1" and rejected["usable_runs"] == "0"
    assert rejected["energy_j_n"] == rejected["wall_s_n"] == "0"
    assert not rejected["energy_j_median"] and not rejected["wall_s_median"]


def test_failure_not_marked_as_complete(tmp_path):
    assert _execute(tmp_path, "raise SystemExit(3)") == 1
    folder = tmp_path / "out/job001/rep01"
    assert json.loads((folder / "failure.json").read_text())["summary"]["exit_code"] == 3
    assert not (folder / "record.json").exists()
    assert not (tmp_path / "out/summary.csv").exists()


def test_probe_does_not_start_work(tmp_path):
    marker = tmp_path / "should-not-exist"
    assert main(["--config", str(_config(tmp_path)), "--probe", "--command", sys.executable,
                 "-B", "-c", f"open({str(marker)!r}, 'w')"]) == 0
    assert not marker.exists()


def test_missing_sensor_never_runs_workload(tmp_path):
    missing = {"name": "sysfs", "path": str(tmp_path / "missing"), "scale": 1}
    assert _execute(tmp_path, "pass", sensor=missing) == 2
    assert not (tmp_path / "out").exists()


def test_nvidia_physical_device_selection(monkeypatch):
    sensor = SimpleNamespace(metadata={"name": "nvml", "devices": [{"uuid": "GPU-a"}]})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    settings = SimpleNamespace(device="cuda:0")
    env = _environment(settings, sensor)
    assert env["FLEX_PROFILE_EXPECTED_UUID"] == env["CUDA_VISIBLE_DEVICES"] == "GPU-a"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert _environment(settings, sensor)["CUDA_VISIBLE_DEVICES"] == "1"


def test_multiple_cards_must_all_report_and_no_summing_peaks(tmp_path):
    trace = [dict(t_s=t, power_w=10., memory_used_bytes=200, error=None) for t in range(8)]
    settings = SimpleNamespace(sensor={"name": "nvml"}, idle_s=0, max_gap_s=1.5, max_drift_fraction=0.1)
    capture = SimpleNamespace(folder=tmp_path, traces={"a": trace, "b": trace},
                              settings=settings, peak_rss=50, events=[dict(name="process", start_s=1, end_s=6)])
    row = report_run(capture, {}, {"kind": "command"}, 0)["summary"]
    assert row["energy_j"] == 100 and row["max_single_board_used_bytes"] == 200
    capture.folder = tmp_path / "partial"
    capture.folder.mkdir()
    capture.traces["b"] = [dict(row, power_w=None, error="lost") for row in trace]
    row = report_run(capture, {}, {"kind": "command"}, 0)["summary"]
    assert row["energy_j"] is None and "missing_energy" in row["quality"]


def test_summary_accepts_fallbacks_but_excludes_missing_measurements(tmp_path):
    row = dict(job=1, kind="command", warmup=False, exit_code=0, method=None, variant=None,
               clients=None, config_sha256=None, wall_s=1, cpu_s=None, peak_allocated_bytes=None,
               peak_reserved_bytes=None, tree_peak_rss_bytes=100, energy_j=10, net_energy_j=None,
               avg_power_w=10)
    write_tables(tmp_path, [dict(row, quality="power_unavailable"),
                            dict(row, quality="counter_stalled"),
                            dict(row, quality="idle_missing"),
                            dict(row, quality="missing_energy,read_errors", energy_j=None)])
    summary, = _read_table(tmp_path / "summary.csv")
    assert summary["flagged_runs"] == summary["runs"] == "4"
    assert summary["usable_runs"] == summary["wall_s_n"] == summary["energy_j_n"] == "2"


@pytest.mark.parametrize("settings", [{"repeats": 0}, {"warmups": True}, {"interval_s": 0},
                                     {"invalid": 1}, {"device": "cuda:4"}, {"idle_s": .01}])
def test_reject_invalid_configuration(tmp_path, settings):
    with pytest.raises(ValueError):
        Settings.load(_config(tmp_path, **settings))


def test_refuse_output_below_checkout(tmp_path):
    assert main(["--config", str(_config(tmp_path)), "--output", str(HERE),
                 "--command", sys.executable, "-B", "-c", "pass"]) == 2
