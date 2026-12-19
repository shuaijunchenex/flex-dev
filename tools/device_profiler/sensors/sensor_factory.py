"""Resolve sensor configuration independently of workload and sampling policy."""
from .base import NoSensor, Sensor
from .hwmon import OrinSensor, SysfsSensor
from .nvml import NvmlSensor


class SensorFactory:
    sensors = {"none": NoSensor, "nvml": NvmlSensor, "orin": OrinSensor, "sysfs": SysfsSensor}

    @classmethod
    def create(cls, name: str, options: dict) -> Sensor:
        if not isinstance(name, str) or name not in cls.sensors:
            raise ValueError(f"Unknown power sensor {name!r}")
        if not isinstance(options, dict):
            raise ValueError("Sensor options must be a mapping")
        try:
            return cls.sensors[name](**options)
        except TypeError as exc:
            raise ValueError(f"Invalid {name} options: {exc}") from exc
