"""Keep process, FLEX and round windows separate. Only sum simultaneously monitored devices."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import json
from math import fsum
from statistics import median, quantiles

from .energy import baseline, integrate


def write_json(path, data):
    # Only a complete file may serve as a successful run marker.
    temp = path.with_name(path.name + ".tmp")
    with temp.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    temp.rename(path)


def _table(path, rows):
    if not rows:
        return
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _maximum(rows, key):
    return max((r[key] for r in rows if r.get(key) is not None), default=None)


def _complete_sum(rows, key):
    values = [row.get(key) for row in rows]
    if values and None not in values:
        return fsum(values)
    return None


def _channel(trace, events, settings):
    """Use local slices. Round aggregation should scale with the trace, not rounds × trace."""
    times = [row["t_s"] for row in trace]
    windows = {}
    for name, event in events.items():
        a, b = event["start_s"], event["end_s"]
        left, right = bisect_left(times, a), bisect_right(times, b)
        rows = trace[bisect_left(times, a-settings.max_gap_s):bisect_right(times, b+settings.max_gap_s)]
        data = integrate(rows, a, b, max_gap_s=settings.max_gap_s)
        raw = trace[left:right]
        data.update(board_peak_used_bytes=_maximum(raw, "memory_used_bytes"),
                    peak_temperature_c=_maximum(raw, "temperature_c"),
                    read_errors=sum(bool(r["error"]) for r in raw))
        if data["samples"] < 2:
            data["warnings"].append("too_few_samples")
            data.update(energy_j=None, energy_source=None, avg_power_w=None, peak_power_w=None)
        if settings.sensor["name"] == "nvml" and b - a < 1:
            data["warnings"].append("short_nvml_window")
        windows[name] = data

    idle = baseline(windows.get("idle_before", {}), windows.get("idle_after", {}),
                    settings.max_drift_fraction)
    for name, data in windows.items():
        if name in ("idle_before", "idle_after"):
            continue
        data.update(idle_w=idle["idle_w"], drift_fraction=idle["drift_fraction"])
        if settings.idle_s:
            data["warnings"].extend(idle["warnings"])
        if idle["idle_w"] is not None and data["energy_j"] is not None:
            duration = events[name]["end_s"] - events[name]["start_s"]
            data["net_energy_j"] = data["energy_j"] - idle["idle_w"] * duration
    return windows


def report_run(capture, workload, identity, status):
    folder = capture.folder
    events = {e["name"]: e for e in capture.events}
    process = events["process"]
    primary = "process"
    if status == 0 and identity["kind"] == "flex":
        primary = "flex"
        events[primary] = dict(name=primary, start_s=workload["start_s"], end_s=workload["end_s"])
    path = folder / "worker/phases.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["name"] in events:
                    raise ValueError("Duplicate phase " + event["name"])
                events[event["name"]] = event
    for name, event in events.items():
        if name not in ("idle_before", "idle_after") and not (
                process["start_s"] <= event["start_s"] <= event["end_s"] <= process["end_s"]):
            raise ValueError(f"Out-of-bounds process timestamps: {name}")
        event["wall_s"] = event["end_s"] - event["start_s"]
    with (folder / "events.jsonl").open("x", encoding="utf-8") as f:
        for row in sorted(events.values(), key=lambda e: e["start_s"]):
            f.write(json.dumps(row, allow_nan=False) + "\n")

    channels = {dev: _channel(samples, events, capture.settings) for dev, samples in capture.traces.items()}
    rows = []
    for dev, windows in channels.items():
        for name, values in windows.items():
            rows.append(dict(device_id=dev, **events[name], **values))
            rows[-1]["warnings"] = ",".join(values["warnings"])
    _table(folder / "phases.csv", rows or list(events.values()))
    measured = [windows[primary] for windows in channels.values()]
    duration = events[primary]["wall_s"]
    joules = _complete_sum(measured, "energy_j")
    net = _complete_sum(measured, "net_energy_j")
    samples = workload.get("samples")
    flags = {flag for result in measured for flag in result["warnings"]}
    if measured and joules is None:
        flags.add("missing_energy")
    if any(m["read_errors"] for m in measured):
        flags.add("read_errors")
    row = dict(**identity, exit_code=status, phase=primary, method=workload.get("method"),
               variant=workload.get("variant"), clients=workload.get("clients"),
               device=workload.get("device"), gpu_uuid=workload.get("gpu_uuid"),
               gpu_name=workload.get("gpu_name"), wire_dtype=workload.get("wire_dtype"),
               config_sha256=workload.get("config_sha256"), training_dtype=workload.get("training_dtype"),
               process_wall_s=process["wall_s"], wall_s=duration, cpu_s=workload.get("cpu_s"),
               samples=samples, rounds=workload.get("rounds"), device_ids=",".join(channels),
               peak_allocated_bytes=workload.get("peak_allocated_bytes"),
               peak_reserved_bytes=workload.get("peak_reserved_bytes"),
               tree_peak_rss_bytes=capture.peak_rss,
               max_single_board_used_bytes=_maximum(measured, "board_peak_used_bytes"),
               energy_j=joules, net_energy_j=net, avg_power_w=joules/duration if joules is not None else None,
               joules_per_train_sample=joules/samples if joules is not None and samples else None,
               seconds_per_train_sample=duration/samples if samples else None,
               quality=",".join(sorted(flags)) or ("ok" if channels else "no_sensor"))
    return dict(summary=row, workload=workload, devices=channels)


def write_tables(root, rows):
    _table(root / "device_table.csv", rows)
    grouped = defaultdict(list)
    for row in rows:
        if not row["warmup"] and row["exit_code"] == 0:
            grouped[row["job"]].append(row)
    summaries = []
    # A missing secondary channel need not invalidate a complete counter or power estimate.
    invalid = {"missing_energy", "idle_missing", "idle_drift"}
    for job, group in grouped.items():
        first = group[0]
        usable = [r for r in group if invalid.isdisjoint(r["quality"].split(","))]
        row = dict(job=job, method=first["method"], variant=first["variant"], clients=first["clients"],
                   config_sha256=first["config_sha256"], runs=len(group),
                   flagged_runs=sum(r["quality"] not in ("ok", "no_sensor") for r in group),
                   usable_runs=len(usable))
        for key in ("wall_s", "cpu_s", "peak_allocated_bytes", "peak_reserved_bytes",
                    "tree_peak_rss_bytes", "energy_j", "net_energy_j", "avg_power_w"):
            data = [r[key] for r in usable if r[key] is not None]
            row[key + "_n"] = len(data)
            row[key + "_median"] = median(data) if data else None
            iqr = None
            if len(data) >= 2:
                q1, _, q3 = quantiles(data, n=4, method="inclusive")
                iqr = q3 - q1
            row[key + "_iqr"] = iqr
        summaries.append(row)
    _table(root / "summary.csv", summaries)
