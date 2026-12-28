"""Synthetic power traces, with no device or training dependencies."""
import math

import pytest

from tools.device_profiler.energy import baseline, integrate


def _sample(t, watts=None, joules=None):
    return dict(t_s=t, power_w=watts, energy_j=joules, memory_used_bytes=100, temperature_c=38)


def test_irregular_sampling_interpolates_both_boundaries_and_prefers_counter():
    rows = [_sample(0, 0, 100), _sample(2, 4, 110), _sample(5, 10, 128)]
    got = integrate(rows, 1, 4, max_gap_s=3, idle_w=6)
    assert got["samples"] == 1
    assert got["counter_j"] == got["energy_j"] == 17
    assert got["integrated_j"] == 15
    assert got["energy_source"] == "counter"
    assert got["avg_power_w"] == pytest.approx(17 / 3)
    assert got["peak_power_w"] == 8
    assert got["net_energy_j"] == -1
    assert not got["warnings"]


def test_power_only_short_interval_and_nonuniform_trapezoids():
    rows = [dict(t_s=0, power_w=1), dict(t_s=2, power_w=5), dict(t_s=3, power_w=1)]
    got = integrate(rows, 0.5, 1.5, max_gap_s=2)
    assert got["samples"] == 0
    assert got["counter_j"] is got["net_energy_j"] is None
    assert got["integrated_j"] == got["energy_j"] == 3
    assert got["peak_power_w"] == 4
    assert got["energy_source"] == "integrated"
    assert got["counter_status"] == "unavailable" and not got["warnings"]
    whole = integrate(rows, 0, 3, max_gap_s=2)
    assert whole["samples"] == 3 and whole["energy_j"] == 9
    assert whole["peak_power_w"] == 5


def test_counter_only_can_supply_mean_but_not_peak():
    rows = [_sample(0, joules=200), _sample(2, joules=220)]
    got = integrate(rows, 0.5, 1.75, max_gap_s=2)
    assert got["energy_j"] == 12.5 and got["avg_power_w"] == 10
    assert got["peak_power_w"] is got["integrated_j"] is None
    assert "power_unavailable" in got["warnings"]


@pytest.mark.parametrize("rows", [
    [], [_sample(0, 10, 0)], [_sample(0), _sample(1)],
    [_sample(0.1, 10, 0), _sample(1, 10, 1)],
    [_sample(0, 10, 0), _sample(0.9, 10, 1)],
    [_sample(0, -1), _sample(1, math.nan)],
    [_sample(0, math.inf), _sample(1, False)],
])
def test_missing_or_unbracketed_traces_never_imply_zero(rows):
    got = integrate(rows, 0, 1, max_gap_s=1, idle_w=5)
    assert all(got[k] is None for k in ("energy_j", "net_energy_j", "energy_source", "avg_power_w",
                                         "peak_power_w", "integrated_j", "counter_j"))
    assert got["warnings"]


def test_large_unobserved_intervals_cannot_be_hidden_by_clipping():
    got = integrate([_sample(0, 10, 0), _sample(30, 10, 300)], 14, 15, max_gap_s=2)
    assert got["energy_j"] is None
    assert set(got["warnings"]) == {"counter_gap", "power_gap"}


def test_missing_channels_checked_independently():
    rows = [_sample(0, 1, 5), _sample(1, 2), _sample(2, 3, 8)]
    got = integrate(rows, 0, 2, max_gap_s=1)
    assert got["energy_source"] == "integrated" and got["energy_j"] == 4
    assert got["counter_j"] is None and "counter_gap" in got["warnings"]
    got = integrate(rows, 0, 2, max_gap_s=2)
    assert got["energy_j"] == 3 and "counter_missing_samples" in got["warnings"]
    rows[1] = _sample(1, None, 6)
    got = integrate(rows, 0, 2, max_gap_s=1)
    assert got["energy_j"] == 3 and "power_gap" in got["warnings"]
    assert got["peak_power_w"] is None


def test_counter_reset_inside_window_even_if_endpoint_delta_is_positive():
    rows = [_sample(t, 5, j) for t, j in enumerate((20, 80, 10, 40))]
    got = integrate(rows, 0, 3, max_gap_s=1)
    assert got["energy_source"] == "integrated" and got["energy_j"] == 15
    assert got["counter_j"] is None and "counter_reset" in got["warnings"]
    assert integrate(rows, 2, 3, max_gap_s=1)["energy_j"] == 30
    assert integrate(rows, 0, 1, max_gap_s=1)["energy_j"] == 60


def test_stalled_counter_retained_separately_from_real_zero_power():
    got = integrate([_sample(0, 4, 5), _sample(1, 4, 5)], 0, 1, max_gap_s=1)
    assert got["counter_j"] == 0 and got["energy_j"] == 4
    assert "counter_stalled" in got["warnings"]
    zero = integrate([_sample(0, 0, 5), _sample(1, 0, 5)], 0, 1, max_gap_s=1)
    assert zero["energy_j"] == 0 and not zero["warnings"]


def test_stalled_counter_without_usable_power_cannot_establish_zero_energy():
    rows = [_sample(0, joules=5), _sample(1, joules=5)]
    got = integrate(rows, 0, 1, max_gap_s=1, idle_w=3)
    assert got["counter_j"] == 0 and got["counter_status"] == "stalled"
    assert "counter_stalled" in got["warnings"]
    assert all(got[k] is None for k in ("energy_j", "energy_source", "avg_power_w", "net_energy_j"))


@pytest.mark.parametrize("times", [(0, 1, 1), (0, 2, 1), (0, math.nan, 2), (0, None, 1)])
def test_corrupt_timestamps_rejected(times):
    got = integrate([_sample(t, 2, 3) for t in times], 0, 1, max_gap_s=3)
    assert got["energy_j"] is None and "invalid_timestamps" in got["warnings"]


def test_clock_rounding_does_not_invalidate_exact_sampling_interval():
    rows = [_sample(1000.0, 10), _sample(1000.1, 10), _sample(1000.2, 10)]
    assert integrate(rows, 1000, 1000.2, max_gap_s=0.1)["energy_j"] == pytest.approx(2)


def test_baseline_and_drift_threshold():
    a, b = dict(avg_power_w=9), dict(avg_power_w=11)
    assert baseline(a, b, 0.2) == dict(idle_w=10, drift_fraction=0.2, warnings=[])
    assert baseline(b, a, 0.1) == dict(idle_w=None, drift_fraction=0.2, warnings=["idle_drift"])
    assert baseline(dict(avg_power_w=0), dict(avg_power_w=0), 0)["idle_w"] == 0
    empty = integrate([], 1, 1, max_gap_s=1)
    assert "empty_window" in empty["warnings"]
    assert baseline(empty, b, 1) == dict(idle_w=None, drift_fraction=None, warnings=["idle_missing"])


def test_invalid_parameters_fail_loudly():
    with pytest.raises(ValueError):
        integrate([], 0, 1, max_gap_s=0)
    with pytest.raises(ValueError):
        integrate([], 0, 1, max_gap_s=1, idle_w=-5)
    with pytest.raises(ValueError):
        baseline({}, {}, math.nan)
