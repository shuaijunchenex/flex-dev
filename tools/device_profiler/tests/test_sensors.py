"""Hardware-independent tests for unit conversion, device identity and failure handling."""
import json
import sys
from types import SimpleNamespace

import pytest

from tools.device_profiler.sensors import Reading, Sensor, SensorFactory


def test_lazy_optional_driver(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)
    sensor = SensorFactory.create("none", {})
    assert isinstance(sensor, Sensor)
    assert sensor.read() == []
    assert sensor.metadata["devices"] == []
    sensor.close()
    with pytest.raises(RuntimeError, match="nvidia-ml-py"):
        SensorFactory.create("nvml", {"devices": [0]})


@pytest.mark.parametrize("name, options", [
    ("mystery", {}), ("none", {"xyz": 1}), ("nvml", {}), ("nvml", {"devices": []}),
    ("nvml", {"devices": [True]}), ("nvml", {"devices": [-1]}), ("nvml", {"devices": ["0"]}),
    ("sysfs", {"path": "test"}), ("sysfs", {"path": "test", "scale": -1}),
    ("sysfs", {"path": "test", "scale": float("nan")}),
])
def test_invalid_settings(name, options):
    with pytest.raises(ValueError):
        SensorFactory.create(name, options)


def test_external_meter_conversion_and_invalid_values(tmp_path):
    path = tmp_path / "power1_input"
    path.write_text("2500000\n")
    sensor = SensorFactory.create("sysfs", {"path": str(path), "scale": 0.000001})
    assert sensor.read() == [Reading("sysfs", power_w=2.5)]
    json.dumps(sensor.metadata, allow_nan=False)
    for raw in ("nan", "-1", "inf", "unknown"):
        path.write_text(raw)
        sample, = sensor.read()
        assert sample.error and sample.power_w is None
    path.write_text("0")
    assert sensor.read() == [Reading("sysfs", power_w=0.0)]


def _rail(folder, index, name, voltage=12000, current=750):
    folder.mkdir(exist_ok=True)
    (folder / "name").write_text("ina3221\n")
    (folder / f"in{index}_label").write_text(name + "\n")
    (folder / f"in{index}_input").write_text(str(voltage))
    (folder / f"curr{index}_input").write_text(str(current))


def test_orin_reads_one_matching_rail_and_preserves_partial_samples(tmp_path):
    folder = tmp_path / "hwmon7"
    _rail(folder, 1, "VDD_CPU_GPU_CV", 5000)
    _rail(folder, 2, "VDD_IN")
    sensor = SensorFactory.create("orin", {"hwmon": str(tmp_path)})
    assert sensor.read() == [Reading("VDD_IN", power_w=9.0, voltage_v=12.0, current_a=0.75)]
    assert sensor.metadata["devices"][0]["scope"] == "module"
    json.dumps(sensor.metadata)
    (folder / "curr2_input").write_text("bad")
    row, = sensor.read()
    assert row.error and row.voltage_v == 12 and row.current_a is None and row.power_w is None
    alternate = SensorFactory.create("orin", {"hwmon": str(folder), "rail": "VDD_CPU_GPU_CV"})
    assert alternate.read()[0].power_w == 3.75
    assert alternate.metadata["devices"][0]["scope"] == "rail"


def test_orin_no_automatic_fallback_or_duplicate_rail(tmp_path):
    one, two = tmp_path / "hwmon1", tmp_path / "hwmon2"
    _rail(one, 1, "VDD_GPU_SOC")
    with pytest.raises(ValueError, match="VDD_GPU_SOC"):
        SensorFactory.create("orin", {"hwmon": tmp_path})
    _rail(one, 2, "VDD_IN")
    _rail(two, 1, "VDD_IN")
    with pytest.raises(ValueError, match="found 2"):
        SensorFactory.create("orin", {"hwmon": tmp_path})
    assert SensorFactory.create("orin", {"hwmon": one}).read()[0].power_w == 9


class FakeNvmlError(Exception):
    def __init__(self, value):
        self.value = value


@pytest.fixture
def nv(monkeypatch):
    calls = []
    binding = SimpleNamespace(
        NVMLError=FakeNvmlError, NVML_ERROR_NOT_SUPPORTED=3, NVML_TEMPERATURE_GPU=0,
        calls=calls, nvmlInit=lambda: calls.append("init"), nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetHandleByUUID=lambda uuid: int(uuid.decode().removeprefix("GPU-")),
        nvmlDeviceGetUUID=lambda handle: f"GPU-{handle}".encode(),
        nvmlDeviceGetIndex=lambda handle: handle, nvmlDeviceGetName=lambda handle: "test",
        nvmlDeviceGetPowerUsage=lambda handle: 35125 + handle * 1000,
        nvmlDeviceGetTotalEnergyConsumption=lambda handle: 128000 + handle,
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(used=3 * 1024**3),
        nvmlDeviceGetTemperature=lambda handle, sensor: 64,
    )
    monkeypatch.setitem(sys.modules, "pynvml", binding)
    return binding


def test_nvml_mixed_physical_selectors_units_and_close(nv, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    sensor = SensorFactory.create("nvml", {"devices": [2, "GPU-0"]})
    assert [d["uuid"] for d in sensor.metadata["devices"]] == ["GPU-2", "GPU-0"]
    assert [d["index"] for d in sensor.metadata["devices"]] == [2, 0]
    first, second = sensor.read()
    assert first == Reading("GPU-2", 37.125, 128.002, 3 * 1024**3, 64)
    assert second == Reading("GPU-0", 35.125, 128, 3 * 1024**3, 64)
    json.dumps(sensor.metadata)
    sensor.close()
    sensor.close()
    assert nv.calls == ["init", "shutdown"]
    with pytest.raises(RuntimeError, match="closed"):
        sensor.read()


def test_nvml_duplicate_physical_device_is_rejected(nv):
    with pytest.raises(ValueError, match="Duplicate GPU"):
        SensorFactory.create("nvml", {"devices": [0, "GPU-0"]})
    assert nv.calls == ["init", "shutdown"]


def test_nvml_unsupported_and_intermittent_queries_are_isolated(nv):
    def energy(handle):
        if handle == 0:
            raise FakeNvmlError(nv.NVML_ERROR_NOT_SUPPORTED)
        return 50000

    def power(handle):
        if handle == 1:
            raise FakeNvmlError(99)
        return 65000

    nv.nvmlDeviceGetTotalEnergyConsumption = energy
    nv.nvmlDeviceGetPowerUsage = power
    sensor = SensorFactory.create("nvml", {"devices": [0, 1]})
    a, b = sensor.read()
    assert a.power_w == 65 and a.energy_j is None and a.error is None
    assert sensor.metadata["devices"][0]["unsupported"] == ["energy_j"]
    assert b.power_w is None and b.energy_j == 50 and "power_w" in b.error
    nv.nvmlDeviceGetPowerUsage = lambda handle: 9000
    assert sensor.read()[1].power_w == 9
    del nv.nvmlDeviceGetPowerUsage
    a, b = sensor.read()
    assert a.power_w is None and a.energy_j is None and a.error
    assert b.energy_j == 50 and b.power_w is None
    sensor.close()
