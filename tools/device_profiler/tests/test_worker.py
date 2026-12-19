"""Worker invariants without importing FLEX or requiring a live GPU."""
from io import StringIO
import json
from types import SimpleNamespace
from unittest.mock import Mock, call
from uuid import UUID

import pytest

from tools.device_profiler import worker


def test_cpu_does_not_initialize_cuda():
    cuda = Mock()
    assert worker._device("cpu", cuda) == ("cpu", None)
    assert not cuda.mock_calls
    cuda.is_available.return_value = False
    assert worker._device("auto", cuda) == ("cpu", None)
    with pytest.raises(RuntimeError, match="one visible"):
        worker._device("cuda:0", cuda)


def test_reject_implicit_data_parallel_and_normalize_logical_device_uuid():
    cuda = Mock()
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 2
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        worker._device("auto", cuda)
    cuda.device_count.return_value = 1
    uid = UUID("12345678-1234-4321-abcd-123456789abc")
    for raw in (uid.bytes, str(uid), f"GPU-{uid}"):
        cuda.get_device_properties.return_value = SimpleNamespace(uuid=raw)
        assert worker._device("cuda:0", cuda) == ("cuda:0", f"GPU-{uid}")
    cuda.get_device_properties.return_value = SimpleNamespace()
    assert worker._device("auto", cuda) == ("cuda:0", None)
    cuda.set_device.assert_called_with(0)


def test_worker_only_accepts_an_unambiguous_nvml_match(monkeypatch):
    expected = "GPU-12345678-1234-4321-abcd-123456789abc"
    monkeypatch.setenv("FLEX_PROFILE_EXPECTED_UUID", expected)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    worker._check_gpu("cuda:0", expected.upper())
    with pytest.raises(RuntimeError, match="full GPU UUID"):
        worker._check_gpu("cuda:0", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", expected)
    worker._check_gpu("cuda:0", None)
    for dev, uuid in (("cuda:0", "GPU-other"), ("cpu", None)):
        with pytest.raises(RuntimeError, match="NVML expects"):
            worker._check_gpu(dev, uuid)


def test_nested_profilers_cannot_invalidate_cuda_peak_silently():
    timeline = worker._Timeline(StringIO(), 1, Mock())
    timeline.advance("round_1")
    with pytest.raises(RuntimeError, match="resets the CUDA peak"):
        timeline.round_completed(0, {}, SimpleNamespace(profile=True))


def test_sync_each_phase_reset_peak_only_once(monkeypatch):
    cuda = Mock()
    cuda.max_memory_allocated.return_value = 512
    cuda.max_memory_reserved.return_value = 1024
    stream = StringIO()
    clock = SimpleNamespace(perf_counter=iter([100, 102, 109, 112, 113]).__next__,
                            process_time=iter([0, 1, 8, 11, 12]).__next__)
    monkeypatch.setattr(worker, "time", clock)
    timeline = worker._Timeline(stream, 2, cuda)
    timeline.advance("round_1")
    timeline.round_completed(0, {}, None)
    timeline.round_completed(1, {}, None)
    result = timeline.finish()
    assert result == dict(start_s=100, end_s=113, wall_s=13, cpu_s=12,
                          peak_allocated_bytes=512, peak_reserved_bytes=1024)
    assert cuda.mock_calls == [call.synchronize(0), call.reset_peak_memory_stats(0)] + [
        call.synchronize(0)] * 4 + [call.max_memory_allocated(0), call.max_memory_reserved(0)]
    phases = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [p["name"] for p in phases] == ["initialize", "round_1", "round_2", "finalize"]
    assert all(a["end_s"] == b["start_s"] for a, b in zip(phases, phases[1:]))
    assert sum(p["cpu_s"] for p in phases) == result["cpu_s"]


def test_incomplete_run_preserves_finished_rounds(tmp_path):
    path = tmp_path / "phases.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        timeline = worker._Timeline(stream, 2)
        timeline.advance("round_1")
        timeline.round_completed(0, {}, None)
        with pytest.raises(RuntimeError, match="Unexpected"):
            timeline.round_completed(0, {}, None)
        with pytest.raises(RuntimeError, match="ended early"):
            timeline.finish()
        timeline.advance(None, failed=True)
        phases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(p["name"], p["status"]) for p in phases] == [
        ("initialize", "completed"), ("round_1", "completed"), ("round_2", "failed")]


def test_original_aliases_and_storage_are_not_touched(tmp_path):
    logger = dict(path="existing-logs")
    cache = dict(enabled=True, root="shared-uploads")
    loader = dict(cache_dir="shared-images", root=".dataset")
    entry = SimpleNamespace(config_path=tmp_path / "example.lr0.001.yaml",
                            runner_yaml=dict(training_logger=logger),
                            server_yaml=dict(data_loader=loader, cache=cache, training_logger=logger),
                            client_yaml=dict(data_loader=loader))
    redirects = worker._isolate(entry, tmp_path)
    assert entry.output == tmp_path / "training/example.lr0.001"
    assert entry.server_yaml["training_logger"]["path"] == entry.output.as_posix() + "/"
    assert entry.runner_yaml["training_logger"] == entry.server_yaml["training_logger"]
    for config in (entry.server_yaml, entry.client_yaml):
        assert config["data_loader"] == dict(cache_dir=(tmp_path / "cache/images").as_posix(), root=".dataset")
    assert entry.server_yaml["cache"]["root"] == (tmp_path / redirects["cache.root"]).as_posix()
    assert (logger["path"], cache["root"], loader["cache_dir"]) == (
        "existing-logs", "shared-uploads", "shared-images")


def test_reject_nonempty_or_repository_directory(tmp_path):
    config = tmp_path / "entry.yaml"
    config.write_text("{}", encoding="utf-8")
    for path in (tmp_path, worker.REPO / "tools"):
        with pytest.raises(SystemExit) as error:
            worker.main([str(config), str(path), "cpu"])
        assert error.value.code == 2
