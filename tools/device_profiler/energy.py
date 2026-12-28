"""Integrate one device's telemetry in the same monotonic clock as its workload."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import pairwise
import math


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _window(rows, key, start, end, max_gap, warnings):
    """Clip one independent channel to the measured interval, never extrapolating."""
    counter = key == "energy_j"
    channel = "counter" if counter else "power"
    points = [(row["t_s"], row[key]) for row in rows if _finite(row.get(key)) and row[key] >= 0]
    if not points:
        # Many valid sensors have no energy counter.
        if not counter or any(row.get(key) is not None for row in rows):
            warnings.append(f"{channel}_unavailable")
        return [], "unavailable"

    times = [t for t, _ in points]
    left, right = bisect_right(times, start) - 1, bisect_left(times, end)
    if left < 0 or right == len(points):
        warnings.append(f"{channel}_incomplete_coverage")
        return [], "incomplete_coverage"

    points = points[left:right + 1]
    if any(b - a > max_gap and not math.isclose(b - a, max_gap, rel_tol=1e-9)
           for a, b in pairwise(times[left:right + 1])):
        warnings.append(f"{channel}_gap")
        return [], "gap"
    if counter and any(y < x for (_, x), (_, y) in pairwise(points)):
        warnings.append("counter_reset")
        return [], "reset"

    if any(start <= row["t_s"] <= end and (not _finite(row.get(key)) or row[key] < 0) for row in rows):
        warnings.append(f"{channel}_missing_samples")

    def interpolate(a, b, t):
        t0, v0 = a
        t1, v1 = b
        return t, v0 + (v1 - v0) * ((t - t0) / (t1 - t0))

    # Compute both before modifying either. A short window can share one pair.
    first = interpolate(points[0], points[1], start)
    last = interpolate(points[-2], points[-1], end)
    points[0], points[-1] = first, last
    return points, "ok"


def integrate(samples: list[dict], start_s: float, end_s: float, *, max_gap_s: float,
              idle_w: float | None = None) -> dict:
    """Prefer cumulative joules, retaining an independent trapezoidal estimate.

    Samples count raw timestamps inside the closed window, excluding interpolated
    endpoints. Mean power uses the selected energy. Peak power comes from the
    clipped power trace only. Missing measurements remain None.
    """
    if not (_finite(start_s) and _finite(end_s) and _finite(max_gap_s) and max_gap_s > 0):
        raise ValueError("Expected finite window endpoints and a positive finite max_gap_s")
    if idle_w is not None and (not _finite(idle_w) or idle_w < 0):
        raise ValueError("Expected a nonnegative finite idle_w or None")
    warnings = []
    result = dict(energy_j=None, energy_source=None, integrated_j=None, counter_j=None,
                  avg_power_w=None, peak_power_w=None, net_energy_j=None, samples=0,
                  warnings=warnings, power_status="unavailable", counter_status="unavailable")
    if end_s <= start_s:
        warnings.append("empty_window")
        return result
    times = [row.get("t_s") for row in samples]
    if not all(map(_finite, times)) or any(t2 <= t1 for t1, t2 in pairwise(times)):
        warnings.append("invalid_timestamps")
        return result

    result["samples"] = bisect_right(times, end_s) - bisect_left(times, start_s)
    power, result["power_status"] = _window(samples, "power_w", start_s, end_s, max_gap_s, warnings)
    counter, result["counter_status"] = _window(samples, "energy_j", start_s, end_s, max_gap_s, warnings)
    if power:
        result["integrated_j"] = math.fsum((b - a) * (x + y) / 2 for (a, x), (b, y) in pairwise(power))
        result["peak_power_w"] = max(w for _, w in power)
        result.update(energy_j=result["integrated_j"], energy_source="integrated")
    if counter:
        result["counter_j"] = counter[-1][1] - counter[0][1]
        if result["counter_j"] == 0 and (not power or result["integrated_j"] > 0):
            # A flat counter alone cannot establish zero energy. Keep any usable power integral.
            result["counter_status"] = "stalled"
            warnings.append("counter_stalled")
        else:
            result.update(energy_j=result["counter_j"], energy_source="counter")
    if result["energy_j"] is not None:
        result["avg_power_w"] = result["energy_j"] / (end_s - start_s)
        if idle_w is not None:
            result["net_energy_j"] = result["energy_j"] - idle_w * (end_s - start_s)
    return result


def baseline(before: dict, after: dict, max_drift_fraction: float) -> dict:
    """Accept the mean of two idle windows only if their symmetric drift is in bounds."""
    if not _finite(max_drift_fraction) or max_drift_fraction < 0:
        raise ValueError("Expected a nonnegative finite max_drift_fraction")
    a, b = before.get("avg_power_w"), after.get("avg_power_w")
    if not all(_finite(w) and w >= 0 for w in (a, b)):
        return dict(idle_w=None, drift_fraction=None, warnings=["idle_missing"])
    mean = (a + b) / 2
    drift = abs(a - b) / mean if mean else 0.0
    if drift > max_drift_fraction:
        return dict(idle_w=None, drift_fraction=drift, warnings=["idle_drift"])
    return dict(idle_w=mean, drift_fraction=drift, warnings=[])
