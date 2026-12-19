"""Optional cross-check of the framework's pooled, zero-based CSV log."""
from __future__ import annotations

import csv
import math

from ..schema import Run


def check_log(run: Run) -> str:
    logs = sorted(run.folder.glob("*.csv"))
    if not logs:
        return "absent"
    if len(logs) != 1:
        return "ambiguous"
    with logs[0].open(encoding="utf-8-sig", newline="") as source:
        header = next((line for line in source if line.startswith("round,")), None)
        if not header:
            return "unrecognized"
        fields = next(csv.reader([header]))
        rows = list(csv.DictReader(source, fieldnames=fields))
    if len(rows) != len(run.records):
        return "length_mismatch"
    for index, (csv_row, record) in enumerate(zip(rows, run.records)):
        n = len(record["correct"])
        if (int(csv_row["round"]) != index
                or not math.isclose(float(csv_row["accuracy"]), sum(record["correct"]) / n, abs_tol=1e-6)
                or not math.isclose(float(csv_row["average_loss"]), sum(record["nll"]) / n, abs_tol=1e-5)):
            return "metrics_mismatch"
    return "verified"
