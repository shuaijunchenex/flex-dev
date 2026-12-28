"""Per-board NVML telemetry. Physical selectors are independent of CUDA_VISIBLE_DEVICES."""
from __future__ import annotations

import math

from .base import Reading, Sensor


def _text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


class NvmlSensor(Sensor):
    def __init__(self, devices: list[int | str]):
        if not isinstance(devices, list) or not devices:
            raise ValueError("nvml.devices must list physical GPU indices or GPU UUIDs")
        for selector in devices:
            if type(selector) is int and 0 <= selector < 2**32:
                continue
            if not (isinstance(selector, str) and selector.startswith("GPU-") and selector.isascii()):
                raise ValueError(f"Invalid NVML physical device selector {selector!r}")
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError("NVML requires the optional nvidia-ml-py package") from exc

        self._nv = pynvml
        self._handles = {}
        self.metadata = dict(name="nvml", devices=[], power_api="nvmlDeviceGetPowerUsage",
                             energy_counter="since_driver_reload")
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as exc:
            raise RuntimeError(f"Could not initialize NVML: {exc}") from exc
        self._open = True
        try:
            for selector in devices:
                self._add_device(selector)
        except BaseException:
            self.close()
            raise

    def _add_device(self, selector):
        nv = self._nv
        try:
            if isinstance(selector, int):
                handle = nv.nvmlDeviceGetHandleByIndex(selector)
            else:
                handle = nv.nvmlDeviceGetHandleByUUID(selector.encode("ascii"))
            uuid = _text(nv.nvmlDeviceGetUUID(handle))
            if isinstance(selector, str) and selector.lower() != uuid.lower():
                raise ValueError(f"Expected full GPU UUID {uuid}, got {selector!r}")
            if uuid in self._handles:
                raise ValueError(f"Duplicate GPU {uuid}")
            device = dict(id=uuid, uuid=uuid, name=_text(nv.nvmlDeviceGetName(handle)),
                          index=nv.nvmlDeviceGetIndex(handle), scope="gpu_board", unsupported=[])
        except nv.NVMLError as exc:
            raise RuntimeError(f"Cannot identify NVML device {selector!r}: {exc}") from exc
        self._handles[uuid] = handle
        self.metadata["devices"].append(device)

    def _read_device(self, device):
        nv = self._nv
        handle = self._handles[device["id"]]
        # Power is in mW, averaged over ~1 s on Ampere (except GA100) and newer.
        # The optional cumulative energy counter is independent and returns mJ.
        queries = {
            "power_w": lambda: nv.nvmlDeviceGetPowerUsage(handle) / 1000,
            "energy_j": lambda: nv.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000,
            "memory_used_bytes": lambda: nv.nvmlDeviceGetMemoryInfo(handle).used,
            "temperature_c": lambda: nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
        }
        values, errors = {}, []
        for field, query in queries.items():
            if field in device["unsupported"]:
                continue
            try:
                value = query()
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid NVML reading {value}")
                values[field] = value
            except (AttributeError, nv.NVMLError) as exc:
                if isinstance(exc, AttributeError) or exc.value == nv.NVML_ERROR_NOT_SUPPORTED:
                    device["unsupported"].append(field)
                else:
                    errors.append(f"{field}: {exc}")
            except (TypeError, ValueError) as exc:
                errors.append(f"{field}: {exc}")
        if "power_w" not in values and "energy_j" not in values:
            errors.append("No board power or energy measurement")
        return Reading(device["id"], **values, error=", ".join(errors) or None)

    def read(self):
        if not self._open:
            raise RuntimeError("NVML sensor is closed")
        return [self._read_device(device) for device in self.metadata["devices"]]

    def close(self):
        if self._open:
            self._open = False
            self._nv.nvmlShutdown()
