"""Sample the board and a separately launched process on the controller's monotonic clock."""
from __future__ import annotations

import csv
from dataclasses import asdict, fields
from pathlib import Path
import subprocess
from time import perf_counter, sleep

import psutil

from .sensors import Reading, Sensor
from .settings import Settings


def _resources(process):
    """Sum sampled resident sets. Shared pages may appear in more than one process."""
    if process is None:
        return {}
    try:
        processes = [process, *process.children(recursive=True)]
    except psutil.Error:
        processes = [process]
    rss, cpu, count = 0, 0., 0
    for item in processes:
        try:
            with item.oneshot():
                mem = item.memory_info().rss
                times = item.cpu_times()
        except psutil.Error:
            continue
        rss += mem
        cpu += times.user + times.system
        count += 1
    return dict(processes=count, tree_rss_bytes=rss, live_tree_cpu_s=cpu) if count else {}


class Capture:
    """One run. Sample during launch, steady work and exit as well as both idle windows."""

    def __init__(self, folder: Path, sensor: Sensor, settings: Settings):
        self.folder, self.sensor, self.settings = folder, sensor, settings
        self.traces = {d["id"]: [] for d in sensor.metadata["devices"]}
        self.peak_rss = None
        self.events = []
        self.process = None

    def _sample(self, phase):
        start = perf_counter()
        readings = self.sensor.read()
        end = perf_counter()
        timestamp = (start + end) / 2
        if {r.device for r in readings} != set(self.traces) or len(readings) != len(self.traces):
            raise ValueError("Sensor device list changed during sampling")
        for reading in readings:
            row = dict(t_s=timestamp, phase=phase, read_s=end-start, **asdict(reading))
            self.power.writerow(row)
            self.traces[reading.device].append(row)
        usage = _resources(self.process)
        self.resources.writerow(dict(t_s=perf_counter(), phase=phase, **usage))
        if usage:
            self.peak_rss = max(self.peak_rss or 0, usage["tree_rss_bytes"])

    def _idle(self, name):
        if not self.settings.idle_s:
            return
        self._sample(name)
        start = perf_counter()
        end = start + self.settings.idle_s
        while True:
            remaining = end - perf_counter()
            if remaining <= 0:
                break
            sleep(min(remaining, self.settings.interval_s))
            self._sample(name)
        self.events.append(dict(name=name, start_s=start, end_s=end))

    def _launch(self, argv, env, log):
        self._sample("before_launch")
        start = perf_counter()
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 env=env, shell=False)
        try:
            try:
                self.process = psutil.Process(child.pid)
            except psutil.NoSuchProcess:
                self.process = None
            while child.poll() is None:
                tick = perf_counter()
                self._sample("process")
                try:
                    child.wait(timeout=max(0., self.settings.interval_s - (perf_counter() - tick)))
                except subprocess.TimeoutExpired:
                    pass
            end = perf_counter()
        finally:
            self.process = None
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        self._sample("after_exit")
        self.events.append(dict(name="process", start_s=start, end_s=end))
        return child.returncode

    def run(self, argv, env):
        with ((self.folder / "power.csv").open("x", newline="", encoding="utf-8", buffering=1) as power,
              (self.folder / "resources.csv").open("x", newline="", encoding="utf-8", buffering=1) as usage,
              (self.folder / "workload.log").open("xb") as log):
            self.power = csv.DictWriter(power, ["t_s", "phase", "read_s", *(f.name for f in fields(Reading))])
            self.resources = csv.DictWriter(usage, ["t_s", "phase", "processes", "tree_rss_bytes",
                                                    "live_tree_cpu_s"])
            self.power.writeheader()
            self.resources.writeheader()
            self._idle("idle_before")
            status = self._launch(argv, env, log)
            self._idle("idle_after")
            return status
