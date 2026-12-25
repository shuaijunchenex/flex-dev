"""Jetson INA3221 rails and external meters with a numeric Linux sysfs node."""
from __future__ import annotations

import math
from pathlib import Path

from .base import Reading, Sensor


def _read_value(path: Path, scale: float) -> float:
    value = float(path.read_text(encoding="ascii").strip()) * scale
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Expected finite nonnegative measurement at {path}")
    return value


class SysfsSensor(Sensor):
    """Use an explicit factor in W per raw unit. Standard powerN_input uses 1e-6."""

    def __init__(self, path: str, scale: float):
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("sysfs requires a positive finite scale in watts per unit")
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise ValueError(f"No power measurement file at {self.path}")
        self.scale = scale
        device = dict(id="sysfs", name=self.path.name, path=str(self.path), scale=scale, scope="external")
        self.metadata = dict(name="sysfs", devices=[device])

    def read(self):
        try:
            return [Reading("sysfs", power_w=_read_value(self.path, self.scale))]
        except (ValueError, OSError) as exc:
            return [Reading("sysfs", error=str(exc))]


class OrinSensor(Sensor):
    """Select exactly one labelled INA3221 rail. Never add potentially overlapping rails."""

    def __init__(self, hwmon: str = "/sys/class/hwmon", rail: str = "VDD_IN"):
        if not isinstance(rail, str) or not rail.strip():
            raise ValueError("Specify one INA3221 rail label")
        root = Path(hwmon)
        if not root.is_dir():
            raise ValueError(f"No hwmon directory at {root}")
        matches, labels = [], set()
        for folder in (root, *sorted(root.glob("hwmon*"))):
            name = folder / "name"
            if name.is_file() and not name.read_text(encoding="ascii").strip().startswith("ina3221"):
                continue
            for path in folder.glob("in[1-3]_label"):
                label = path.read_text(encoding="ascii").strip()
                labels.add(label)
                if label == rail:
                    matches.append(path)
        if len(matches) != 1:
            raise ValueError(f"Expected one INA3221 rail {rail!r} under {root}, found {len(matches)}. "
                             f"Available labels: {sorted(labels)}. Specify hwmon and rail explicitly.")
        channel = matches[0].name[2]
        folder = matches[0].parent.resolve()
        self.rail = rail
        self.voltage = folder / f"in{channel}_input"
        self.current = folder / f"curr{channel}_input"
        if not self.voltage.is_file() or not self.current.is_file():
            raise ValueError(f"Missing voltage or current input for {rail} in {folder}")
        device = dict(id=rail, name=rail, scope="module" if rail == "VDD_IN" else "rail",
                      hwmon=str(folder), channel=int(channel))
        self.metadata = dict(name="orin", devices=[device])

    def read(self):
        # Jetson exposes millivolts and milliamperes on the same channel.
        voltage = current = power = None
        errors = []
        try:
            voltage = _read_value(self.voltage, 0.001)
        except (ValueError, OSError) as exc:
            errors.append(f"voltage_v: {exc}")
        try:
            current = _read_value(self.current, 0.001)
        except (ValueError, OSError) as exc:
            errors.append(f"current_a: {exc}")
        if voltage is not None and current is not None:
            if math.isfinite(voltage * current):
                power = voltage * current
            else:
                errors.append("power_w: non-finite product")
        return [Reading(self.rail, power_w=power, voltage_v=voltage, current_a=current,
                        error=", ".join(errors) or None)]
