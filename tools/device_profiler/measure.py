"""Measure an existing FLEX experiment or an explicit local command, without changing training files."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import psutil
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "tools.device_profiler"

from .capture import Capture
from .reporting import report_run, write_json, write_tables
from .sensors import SensorFactory
from .settings import HERE, REPO, Settings


def _now():
    return datetime.now(timezone.utc).isoformat()


def _version():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                text=True, timeout=5, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _environment(settings, sensor):
    env = os.environ.copy()
    if settings.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if sensor.metadata["name"] == "nvml":
        if settings.device == "cpu":
            raise ValueError("Use device: cuda:0 when measuring a FLEX workload with NVML")
        device = sensor.metadata["devices"][0]
        env.setdefault("CUDA_VISIBLE_DEVICES", device["uuid"])
        env["FLEX_PROFILE_EXPECTED_UUID"] = device["uuid"]
    return env


def _execute(folder, kind, target, sensor, settings, identity):
    capture = Capture(folder, sensor, settings)
    if kind == "flex":
        workdir = folder / "worker"
        workdir.mkdir()
        argv = [sys.executable, "-B", "-u", str(HERE / "worker.py"), str(target), str(workdir), settings.device]
        env = _environment(settings, sensor)
    else:
        argv, env = target, os.environ.copy()
    started, clock = _now(), perf_counter()
    rc = capture.run(argv, env)
    workload = {}
    if kind == "flex" and rc == 0:
        workload = json.loads((workdir / "workload.json").read_text(encoding="utf-8"))
    report = report_run(capture, workload, identity, rc)
    report.update(started_utc=started, clock_origin_s=clock, ended_utc=_now(), sensor=sensor.metadata)
    write_json(folder / ("failure.json" if rc else "record.json"), report)
    return report["summary"]


def _campaign(settings, jobs, sensor, output):
    if output.is_relative_to(REPO):
        raise ValueError("Choose a new output directory outside the FLEX repository")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output is not empty: {output}")
    print(f"Reports: {output}", flush=True)
    meta = dict(created_utc=_now(), commit=_version(), platform=platform.platform(),
                python=platform.python_version(), psutil=psutil.__version__, cpu=platform.processor(),
                physical_memory_bytes=psutil.virtual_memory().total, clock="perf_counter",
                environment={k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                                                            "MKL_NUM_THREADS", "CUDA_DEVICE_ORDER")},
                settings=asdict(settings), sensor=sensor.metadata,
                jobs=[dict(kind=kind, target=target) for kind, target in jobs])
    write_json(output / "meta.json", json.loads(json.dumps(meta, default=str)))
    rows = []
    try:
        for i, (kind, target) in enumerate(jobs, 1):
            for rep in range(1-settings.warmups, settings.repeats+1):
                warmup = rep <= 0
                name = f"warmup{rep + settings.warmups:02}" if warmup else f"rep{rep:02}"
                folder = output / f"job{i:03}" / name
                folder.mkdir(parents=True)
                identity = dict(label=settings.label, job=i, kind=kind, warmup=warmup,
                                repetition=name, folder=folder.relative_to(output).as_posix(),
                                experiment=str(target) if kind == "flex" else None)
                print(f"[{i}/{len(jobs)}] {name} {Path(target).stem if kind == 'flex' else 'command'}", flush=True)
                try:
                    row = _execute(folder, kind, target, sensor, settings, identity)
                except BaseException as exc:
                    write_json(folder / "failure.json", dict(**identity, error=str(exc), type=type(exc).__name__))
                    raise
                rows.append(row)
                print(f"  {row['phase']} {row['wall_s']:.3f} s, quality={row['quality']}", flush=True)
                if row["exit_code"]:
                    print(f"  Exit {row['exit_code']}. Check {folder / 'workload.log'}", file=sys.stderr)
                    break
    finally:
        write_tables(output, rows)
    return int(any(r["exit_code"] or "missing_energy" in r["quality"] for r in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New or empty folder outside the repository")
    parser.add_argument("--probe", action="store_true", help="Read the sensor once, without starting any workload")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--experiment", type=Path, action="append", help="Override YAML inputs. Repeat for more.")
    group.add_argument("--command", nargs=argparse.REMAINDER, help="Explicit program and arguments, without a shell")
    args = parser.parse_args(argv)
    if args.command == []:
        parser.error("Missing executable after --command")
    sensor = None
    try:
        settings = Settings.load(args.config, args.experiment)
        options = dict(settings.sensor)
        sensor = SensorFactory.create(options.pop("name"), options)
        readings = sensor.read()
        if args.probe:
            print(json.dumps(dict(sensor=sensor.metadata, readings=[asdict(row) for row in readings]), indent=2))
            return int(any(row.power_w is None and row.energy_j is None for row in readings))
        if any(row.power_w is None and row.energy_j is None for row in readings):
            raise ValueError("Requested power unavailable. Check --probe or select sensor.name: none.")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = (args.output or settings.output / stamp).resolve()
        return _campaign(settings, settings.jobs(args.command), sensor, output)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, yaml.YAMLError) as exc:
        print(f"Measurement failed: {exc}", file=sys.stderr)
        return 2
    finally:
        if sensor is not None:
            sensor.close()


if __name__ == "__main__":
    raise SystemExit(main())
