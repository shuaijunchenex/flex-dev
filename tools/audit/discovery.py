"""Find camera runs and planned jobs without executing any training entry."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from main_functions.sfl_frontier.camera_results import result_folders


def _automatic_runs(root: Path):
    folders = set(result_folders(root))
    # Ordinary runs that stopped after writing a snapshot still need diagnostics.
    folders.update(p.parent for p in root.rglob("*.resolved.json"))
    folders.update(p.parent for p in root.rglob("record.json"))
    for folder in sorted(folders):
        # P9 writes jobNNN/repNN/record.json and worker/training/<stem>/<stem>.jsonl.
        training = folder.parent.name == "training" and folder.parent.parent.name == "worker"
        rep = folder.parents[2] if training else folder
        if not (re.fullmatch(r"job\d+", rep.parent.name) and re.fullmatch(r"(rep|warmup)\d+", rep.name)
                and (training or (rep / "record.json").is_file())):
            yield folder, None, None
            continue
        if not training and (rep / "worker").is_dir():
            continue
        try:
            record = json.loads((rep / "record.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        summary = record.get("summary") if isinstance(record, dict) else None
        if not training:
            if not isinstance(summary, dict) or summary.get("kind") not in ("flex", "command"):
                yield folder, None, None  # Legacy record.json.
            continue
        workload = record.get("workload") if isinstance(record, dict) else None
        result = folder / f"{folder.name}.jsonl"
        if (rep.name.startswith("rep") and not (rep / "failure.json").exists()
                and isinstance(summary, dict) and summary.get("kind") == "flex"
                and summary.get("warmup") is False and summary.get("exit_code") == 0
                and isinstance(workload, dict) and result.is_file()
                and workload.get("training_result") == result.relative_to(rep / "worker").as_posix()):
            yield folder, rep.parent, int(rep.name[3:])


def discover(inputs: list, base: Path):
    """Return (folder, optional original YAML) pairs and explicit discovery errors."""
    jobs, issues, first_repeats = {}, [], {}

    def include(folder, experiment=None):
        folder = folder.resolve()
        if folder in jobs and experiment and jobs[folder] and jobs[folder] != experiment:
            raise ValueError(f"Two YAML paths for {folder}")
        jobs[folder] = experiment or jobs.get(folder)

    for spec in inputs:
        item = {"path": spec} if isinstance(spec, str) else spec
        if (not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"].strip()
                or set(item) - {"path", "experiment", "queue"} or ("queue" in item and "experiment" in item)):
            raise ValueError("Each input needs a path and optionally an experiment or queue")
        root = (base / item["path"]).resolve()
        if "queue" in item:
            queue = (base / item["queue"]).resolve()
            with queue.open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            if not rows or not {"result", "yaml"}.issubset(rows[0]):
                raise ValueError(f"{queue} must contain result and yaml columns")
            for row in rows:
                include((root / row["result"]).parent, (queue.parent / row["yaml"]).resolve())
        elif "experiment" in item:
            include(root, (base / item["experiment"]).resolve())
        elif root.is_dir():
            found = False
            for folder, job, repeat in _automatic_runs(root):
                found = True
                if job is None:
                    include(folder)
                elif job not in first_repeats or repeat < first_repeats[job][0]:
                    first_repeats[job] = repeat, folder
            if not found:
                issues.append((root, "no_records", "No camera records under this directory"))
        else:
            issues.append((root, "missing_root", "Expected an existing result directory"))
    for _, folder in first_repeats.values():
        include(folder)
    return jobs, issues
