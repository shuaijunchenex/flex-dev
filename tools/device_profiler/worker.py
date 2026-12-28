"""One measured FLEX run in a fresh process. Only this worker loads the training stack."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from uuid import UUID


REPO = Path(__file__).resolve().parents[2]
TEST = REPO / "src/test"


def _device(requested, cuda):
    if requested == "cpu" or (requested == "auto" and not cuda.is_available()):
        return "cpu", None
    if not cuda.is_available() or cuda.device_count() != 1:
        raise RuntimeError("FLEX needs one visible CUDA GPU. Check CUDA_VISIBLE_DEVICES.")
    cuda.set_device(0)
    props = cuda.get_device_properties(0)
    raw = getattr(props, "uuid", None)
    if isinstance(raw, bytes):
        raw = str(UUID(bytes=raw)) if len(raw) == 16 else raw.decode("ascii")
    uid = str(raw) if raw else None
    if uid and not uid.upper().startswith(("GPU-", "MIG-")):
        uid = f"GPU-{uid}"
    return "cuda:0", uid


def _check_gpu(device, gpu_uuid):
    """Verify the physical NVML sensor before any FLEX setup or training."""
    expected = os.environ.get("FLEX_PROFILE_EXPECTED_UUID")
    if expected is None:
        return
    # Older PyTorch builds do not expose UUID. In that case only an explicit,
    # full UUID mask guarantees which physical GPU CUDA logical index zero is.
    observed = gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if device != "cuda:0" or not expected or observed.casefold() != expected.casefold():
        raise RuntimeError(f"NVML expects {expected!r}, FLEX selected {device} ({observed!r}). "
                           "Set CUDA_VISIBLE_DEVICES to the full GPU UUID.")


class _Timeline:
    """Synchronized wall intervals, including evaluation and normal round writers."""

    def __init__(self, stream, rounds, cuda=None):
        self.stream = stream
        self.rounds = rounds
        self.cuda = cuda
        if cuda is not None:
            cuda.synchronize(0)
            cuda.reset_peak_memory_stats(0)  # Once for the entire run, never at round boundaries.
        self.start = self.boundary = time.perf_counter()
        self.cpu_start = self.cpu_boundary = time.process_time()
        self.name = "initialize"

    def advance(self, next_name, *, failed=False):
        if self.cuda is not None and not failed:
            self.cuda.synchronize(0)
        end, cpu = time.perf_counter(), time.process_time()
        event = dict(name=self.name, start_s=self.boundary, end_s=end, cpu_s=cpu - self.cpu_boundary,
                     status="failed" if failed else "completed")
        self.stream.write(json.dumps(event) + "\n")
        self.stream.flush()
        self.boundary, self.cpu_boundary = end, cpu
        self.name = next_name

    def round_completed(self, round_index, traffic, strategy):
        number = round_index + 1
        if self.name != f"round_{number}":
            raise RuntimeError(f"Unexpected end of round {number} during {self.name}")
        if self.cuda is not None and getattr(strategy, "profile", False):
            raise RuntimeError("Nested split profiling resets the CUDA peak during training")
        self.advance("finalize" if number == self.rounds else f"round_{number + 1}")

    def finish(self):
        if self.name != "finalize":
            raise RuntimeError(f"Training ended early during {self.name}")
        self.advance(None)
        return dict(start_s=self.start, end_s=self.boundary, wall_s=self.boundary - self.start,
                    cpu_s=self.cpu_boundary - self.cpu_start,
                    peak_allocated_bytes=self.cuda.max_memory_allocated(0) if self.cuda else None,
                    peak_reserved_bytes=self.cuda.max_memory_reserved(0) if self.cuda else None)


def _isolate(entry, directory):
    """Redirect only runtime storage after FLEX has resolved the original YAML fingerprint."""
    entry.output = directory / "training" / entry.config_path.stem
    overrides = {"training_logger.path": entry.output.relative_to(directory).as_posix()}
    loader = entry.server_yaml.get("data_loader", {})
    # The normal vision smoke batch creates this fixture before launching the entry.
    # A standalone checkout may not have it. Never synthesize a real dataset.
    if (loader.get("catalog") == "synthetic_office"
            and loader.get("root") == "../chatgpt_output/sfl_vision_20261212/smoke/data"
            and not (REPO / loader["root"]).exists()):
        from sfl.common.smoke_data import SmokeData

        SmokeData.make(directory / "smoke_data")
        overrides["data_loader.root"] = "smoke_data"
    for role in (entry.runner_yaml, entry.server_yaml, entry.client_yaml):
        if "training_logger" in role:
            logger = role["training_logger"]
            if any("/" in str(value) or "\\" in str(value) for value in
                   (logger.get("prefix", ""), logger.get("name", ""))):
                raise ValueError("A profiler logger name or prefix cannot include directories")
            role["training_logger"] = dict(logger, path=entry.output.as_posix() + "/")
        if role.get("data_loader", {}).get("cache_dir"):
            overrides["data_loader.cache_dir"] = "cache/images"
            role["data_loader"] = dict(role["data_loader"], cache_dir=(directory / "cache/images").as_posix())
        if "data_loader.root" in overrides and "data_loader" in role:
            role["data_loader"] = dict(role["data_loader"], root=(directory / "smoke_data").as_posix())
        if "cache" in role:
            overrides["cache.root"] = "cache/uploads"
            role["cache"] = dict(role["cache"], root=(directory / "cache/uploads").as_posix())
    return overrides


def _entry_type(strategy):
    from sfl.common.camera_entry import CameraFederatedEntry
    from sfl.one_shot.entry import CameraUploadEntry
    from sfl.vision.entry import CameraSplitEntry

    return {"fedavg_metered": CameraFederatedEntry, "sfl_vision": CameraSplitEntry,
            "sfl_one_shot": CameraUploadEntry}[strategy]


def _run(path: Path, directory: Path, requested: str):
    import torch
    from flex.ml_utils.training_utils import TrainingUtils
    from tools.audit.readers import ReaderFactory, load_roles, read_run

    device, gpu_uuid = _device(requested, torch.cuda)
    _check_gpu(device, gpu_uuid)
    roles = load_roles(path)
    strategy = roles["runner"]["strategy"]["strategy_name"]
    if device == "cuda:0" and strategy == "sfl_vision" and roles["runner"]["strategy"].get("profile"):
        raise ValueError("Disable split profile for a full-run allocator peak")
    ReaderFactory.create(roles).identify()  # Reject unsupported methods before creating any nodes.
    base = _entry_type(strategy)

    class MeasuredEntry(base):
        def before_federated_run(self):
            super().before_federated_run()
            self.fed_runner.runner_strategy.round_listeners.append(timer.round_completed)
            timer.advance("round_1")

    entry = MeasuredEntry(path)
    overrides = _isolate(entry, directory)
    with (directory / "phases.jsonl").open("x", encoding="utf-8") as phases:
        timer = _Timeline(phases, entry.experiment.rounds, torch.cuda if device == "cuda:0" else None)
        try:
            if strategy == "fedavg_metered":
                TrainingUtils.set_seed_all(entry.seed)
            entry.run(device)
            stats = timer.finish()
        except BaseException:
            if timer.name:
                timer.advance(None, failed=True)
            raise

    # The audit reader checks the original YAML, predictions, ledger and P7 protocol.
    run = read_run(entry.output, path)
    report = dict(**stats, method=run.method, variant=run.variant, device=device, gpu_uuid=gpu_uuid,
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                  gpu_name=torch.cuda.get_device_name(0) if device == "cuda:0" else None,
                  config_sha256=run.fingerprint, samples=run.n_train, clients=run.clients,
                  rounds=len(run.records), progress_unit=run.progress_unit, training_dtype=run.training_dtype,
                  wire_dtype=run.wire_dtype, storage_overrides=overrides,
                  training_result=entry.result_file(".jsonl").relative_to(directory).as_posix())
    if strategy == "sfl_one_shot":
        report["cache_enabled"] = run.protocol["cache_enabled"]
        report["cached_samples"] = {
            split: sum(row["cached_samples"] for row in clients.values())
            for split, clients in run.protocol["by_split"].items()
        }
        report["upload_preparation_s"] = run.protocol["timings"]["preparation_seconds"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("device", choices=("auto", "cpu", "cuda:0"))
    args = parser.parse_args(argv)
    path, directory = args.experiment.resolve(), args.directory.resolve()
    if not path.is_file() or path.suffix.lower() not in (".yaml", ".yml"):
        parser.error("Provide an existing FLEX experiment YAML")
    if directory.is_relative_to(REPO) or not directory.is_dir() or any(directory.iterdir()):
        parser.error("Provide an existing empty measurement directory outside the repository")
    os.chdir(TEST)
    sys.path[:0] = [str(TEST), str(TEST.parent), str(REPO)]
    result = _run(path, directory, args.device)
    with (directory / "workload.json").open("x", encoding="utf-8") as target:
        json.dump(result, target, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
