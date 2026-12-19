"""Small, explicit settings for a measurement campaign, independent of training YAML."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import ClassVar

import yaml


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


@dataclass(frozen=True)
class Settings:
    label: str
    sensor: dict
    experiments: tuple[Path, ...]
    device: str
    interval_s: float
    idle_s: float
    max_gap_s: float
    max_drift_fraction: float
    repeats: int
    warmups: int
    output: Path

    fields: ClassVar[set] = {"label", "sensor", "experiments", "device", "interval_s", "idle_s",
                             "max_gap_s", "max_drift_fraction", "repeats", "warmups", "output"}

    @classmethod
    def load(cls, path: Path, experiments=None):
        path = path.resolve()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) - cls.fields:
            raise ValueError(f"Unexpected measurement settings in {path}")

        def number(key, default, low, integer=False):
            value = data.get(key, default)
            if (type(value) not in (int, float) or integer and type(value) is not int
                    or not math.isfinite(value) or value < low):
                raise ValueError(f"Invalid {key}: {value}")
            return value

        sensor = data.get("sensor")
        if not isinstance(sensor, dict) or not isinstance(sensor.get("name"), str):
            raise ValueError("Specify sensor.name explicitly, including 'none' for time and memory only")
        device = data.get("device", "auto")
        if device not in ("auto", "cuda:0", "cpu"):
            raise ValueError("Use auto, cpu, or cuda:0 (one visible GPU per FLEX process)")
        interval = number("interval_s", 0.1, 0.01)
        idle = number("idle_s", 0 if sensor["name"] == "none" else 60, 0)
        if 0 < idle < 2 * interval:
            raise ValueError("Choose an idle window of at least two sample intervals or 0 to disable it")
        paths = data.get("experiments", [])
        if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
            raise ValueError("experiments must be a list of training YAML paths")
        resolved = tuple(p.resolve() for p in experiments) if experiments else tuple(
            (path.parent / p).resolve() for p in paths)
        if len(set(resolved)) != len(resolved):
            raise ValueError("Duplicate training YAML. Use repeats instead")
        label = data.get("label", path.stem)
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Expected a device label")
        return cls(label, sensor, resolved, device, interval, idle, number("max_gap_s", 4 * interval, interval),
                   number("max_drift_fraction", 0.1, 0), number("repeats", 1, 1, True),
                   number("warmups", 0, 0, True),
                   (path.parent / data.get("output", REPO.parent / "chatgpt_output/flex_p9_20261213")).resolve())

    def jobs(self, command):
        if command:
            return [("command", tuple(command))]
        if not self.experiments:
            raise ValueError("Supply a FLEX --experiment YAML or a --command followed by its arguments")
        for path in self.experiments:
            if path.suffix.lower() not in (".yaml", ".yml") or not path.is_file():
                raise ValueError(f"Cannot find experiment YAML: {path}")
        if self.sensor["name"] == "nvml" and len(self.sensor.get("devices", [])) != 1:
            raise ValueError("FLEX uses a single GPU. Use --command for a multi-GPU program.")
        return [("flex", path) for path in self.experiments]
