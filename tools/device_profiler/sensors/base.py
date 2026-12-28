"""One sample per physical device or power rail, expressed in SI units and bytes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    device: str
    power_w: float | None = None
    energy_j: float | None = None
    memory_used_bytes: int | None = None
    temperature_c: float | None = None
    voltage_v: float | None = None
    current_a: float | None = None
    error: str | None = None


class Sensor(ABC):
    metadata: dict

    @abstractmethod
    def read(self) -> list[Reading]:
        """Return available channels. Missing values are never replaced with zero."""

    def close(self) -> None:
        """Release resources, if any."""


class NoSensor(Sensor):
    def __init__(self):
        self.metadata = {"name": "none", "devices": []}

    def read(self):
        return []
