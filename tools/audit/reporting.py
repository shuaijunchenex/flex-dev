"""Write new report directories only. Stream the largest per-client table."""
from __future__ import annotations

import csv
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryFile

from .config import REPO
from .schema import Traffic


class Reports:
    # Keep headers available even for a run with no eligible comparisons.
    headers = {
        "runs": ["run_id", "scene_id", "method", "op", "seed", "status"],
        "rounds": ["run_id", "method", "epoch", "val_accuracy", "test_accuracy", "kib_per_sample"],
        "domains": ["run_id", "method", "epoch", "split", "domain", "accuracy", "nll"],
        "summary": ["run_id", "method", "selected_epoch", "val_accuracy", "test_accuracy", "kib_per_sample"],
        "budgets": ["scene_id", "scope", "group", "budget_kib_per_sample", "status"],
        "targets": ["scene_id", "scope", "group", "target", "status"],
        "comparisons": ["scene_id", "method_a", "method_b", "budget_kib_per_sample", "status"],
        "theory": ["method", "clients", "unit", "kib_per_sample"],
        "crossovers": ["method", "clients", "reference", "critical_clients"],
        "target_comparisons": ["scene_id", "target", "op", "reference", "status"],
        "integrity": ["severity", "status", "run_id", "path", "detail"],
    }

    def __init__(self, output: Path, delimiter: str, *, theory_only=False):
        self.output = output.resolve()
        self.theory_only = theory_only
        if self.output.is_relative_to(REPO):
            raise ValueError("Choose a report directory outside the FLEX repository")
        self.output.mkdir(parents=True, exist_ok=True)
        if any(self.output.iterdir()):
            raise ValueError(f"Output directory is not empty: {self.output}")
        self.tables = {key: [] for key in self.headers}
        self.delimiter = delimiter
        self.extension = ".tsv" if delimiter == "\t" else ".csv"
        self.errors = 0

    def issue(self, status, path, detail, *, run_id="", severity="error"):
        self.errors += int(severity == "error")
        self.tables["integrity"].append(dict(severity=severity, status=status, run_id=run_id,
                                             path=str(path), detail=detail))

    def __enter__(self):
        if self.theory_only:
            return self
        # Eligibility depends on the other seeds. Spool client events until pairing is complete.
        self._stream = TemporaryFile("w+", dir=self.output, newline="", encoding="utf-8")
        names = ["run_id", "method", "seed", "train_samples", *(f.name for f in fields(Traffic)), "up", "down", "total",
                 "client_cumulative_bytes"]
        self.traffic = csv.DictWriter(self._stream, fieldnames=names, delimiter=self.delimiter)
        return self

    def finish_runs(self):
        """Keep rejected runs in the diagnostics only."""
        eligible = {r["run_id"] for r in self.tables["runs"] if r["status"] == "eligible"}
        for table in ("summary", "rounds", "domains"):
            self.tables[table] = [r for r in self.tables[table] if r["run_id"] in eligible]
        for row in self.tables["summary"]:
            row["status"] = "eligible"

        self._stream.seek(0)
        with (self.output / ("traffic" + self.extension)).open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=self.delimiter)
            writer.writerow(self.traffic.fieldnames)
            rows = csv.reader(self._stream, delimiter=self.delimiter)
            writer.writerows(row for row in rows if row[0] in eligible)

    def __exit__(self, exc_type, exc, tb):
        if not self.theory_only:
            self._stream.close()
        if exc_type is not None:
            return
        for table, rows in self.tables.items():
            if self.theory_only and table not in ("theory", "crossovers"):
                continue
            keys = dict.fromkeys(self.headers[table])
            for row in rows:
                keys.update(dict.fromkeys(row))
            with (self.output / (table + self.extension)).open("x", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(keys), delimiter=self.delimiter)
                writer.writeheader()
                writer.writerows(rows)
