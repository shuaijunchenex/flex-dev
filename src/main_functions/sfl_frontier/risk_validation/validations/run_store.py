from __future__ import annotations

import json
import os
import time
from pathlib import Path

import yaml


class RunStore:
    """
    " One output folder per study: ``runs/<name>/{resolved.yaml, record.json}`` plus summaries.

    A run whose ``record.json`` exists is never repeated, so a study can be resumed by running
    it again. ``resolved.yaml`` holds every section the run used and can be replayed on its own.
    Folders written before the experiments had descriptive names (``v1`` .. ``v5``) are renamed on
    opening, and so are runs written when the families had one- or two-letter names (``F``, ``R``,
    ``REF``, ``T``, ``TL``, ``FL``): their folders, the jobs inside their records and the learning-rate
    keys, so an older study resumes with its finished runs.
    """

    LEGACY_NAMES = {"v1": "estimator_recovery", "v2": "real_data_check", "v3": "frontier_pilot",
                    "v4": "theory_match", "v5": "pretraining_overlap"}
    LEGACY_FAMILIES = {"F": "frozen_features", "R": "raw_images", "REF": "reference_images", "T": "trainable_front",
                       "TL": "split_lora", "FL": "federated"}
    FAMILY_MARKER = ".family_names"
    FAMILY_SEGMENT = 3                  # runs/<prefix>/<dataset>/<condition>/<family>/...

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._rename_legacy()
        self._rename_families()
        return

    @classmethod
    def family_word(cls, segment: str) -> str | None:
        """
        " The current name of a run-path family segment written with the short names (``lr-F``, ``R-noaug``, ...),
        " or None when it is not one
        """
        prefix = "lr-" if segment.startswith("lr-") else ""
        base, _, suffix = segment[len(prefix):].partition("-")
        if base not in cls.LEGACY_FAMILIES or suffix not in ("", "noaug"):
            return None
        return prefix + cls.LEGACY_FAMILIES[base] + ("-unaugmented" if suffix else "")

    @classmethod
    def learning_rate_key(cls, key: str) -> str:
        family, sep, rest = key.partition(":")
        return cls.LEGACY_FAMILIES.get(family, family) + sep + rest

    def _rename_families(self) -> None:
        """
        " Rename short family names once per study; one process migrates while the others wait for its marker
        """
        runs = self.root / "runs"
        marker, lock = runs / self.FAMILY_MARKER, runs / (self.FAMILY_MARKER + ".lock")
        if marker.is_file():
            return
        runs.mkdir(parents=True, exist_ok=True)
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            deadline = time.time() + 3600
            while not marker.is_file() and lock.exists():
                if time.time() > deadline:
                    raise RuntimeError(f"{lock} has waited for an hour: if no other process is renaming the study's "
                                       "family names (an interrupted run left it behind), delete it and start again")
                time.sleep(1.0)
            if not marker.is_file():
                raise RuntimeError(f"another process failed to rename the family names in {runs}; "
                                   "open the study again to retry the migration")
            return
        try:
            renamed = 0
            for folder in sorted(runs.glob("/".join(["*"] * (self.FAMILY_SEGMENT + 1)))):
                word = self.family_word(folder.name) if folder.is_dir() else None
                if not word:
                    continue
                if (folder.parent / word).exists():
                    raise RuntimeError(f"{folder} and {folder.parent / word} both exist: merge them by hand "
                                       "(the short name is the older one) and open the study again")
                folder.rename(folder.parent / word)
                renamed += 1
            # Every record is checked, not only the folders renamed now, so a retry finishes an interrupted migration
            for path in runs.rglob("record.json"):
                self._rename_job(path, json.loads, lambda data: json.dumps(data, default=self._plain),
                                 lambda data: data.get("extra", {}))
            for path in runs.rglob("resolved.yaml"):
                self._rename_job(path, yaml.safe_load, lambda data: yaml.safe_dump(data, sort_keys=False),
                                 lambda data: data)
            for name in ("learning_rates.json", "learning_rates.previous.json"):
                path = self.root / "frontier_pilot" / name
                if path.is_file():
                    rates = json.loads(path.read_text(encoding="utf-8"))
                    path.write_text(json.dumps({self.learning_rate_key(k): v for k, v in rates.items()}, indent=2),
                                    encoding="utf-8")
            marker.write_text(json.dumps({"renamed_folders": renamed}), encoding="utf-8")
        finally:
            os.close(handle)
            lock.unlink(missing_ok=True)
        return

    def _rename_job(self, path: Path, load, dump, holder) -> None:
        data = load(path.read_text(encoding="utf-8")) or {}
        job = holder(data).get("job") if isinstance(holder(data), dict) else None
        if not isinstance(job, dict):
            return
        changed = job.get("family") in self.LEGACY_FAMILIES
        if changed:
            job["family"] = self.LEGACY_FAMILIES[job["family"]]
        if isinstance(job.get("name"), str):
            parts = job["name"].split("/")
            word = self.family_word(parts[self.FAMILY_SEGMENT]) if len(parts) > self.FAMILY_SEGMENT else None
            if word:
                parts[self.FAMILY_SEGMENT] = word
                job["name"] = "/".join(parts)
                changed = True
        if changed:
            path.write_text(dump(data), encoding="utf-8")
        return

    def _rename_legacy(self) -> None:
        for parent in (self.root, self.root / "runs"):
            for old, new in self.LEGACY_NAMES.items():
                if (parent / old).is_dir() and not (parent / new).exists():
                    try:
                        (parent / old).rename(parent / new)
                    except OSError:
                        pass                # another process renamed it first
        return

    def path(self, name: str) -> Path:
        return self.root / "runs" / name

    def done(self, name: str) -> bool:
        return (self.path(name) / "record.json").is_file()

    def save(self, name: str, resolved: dict, record: dict) -> None:
        folder = self.path(name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
        (folder / "record.json").write_text(json.dumps(record, default=self._plain), encoding="utf-8")
        return

    def load(self, name: str) -> dict:
        return json.loads((self.path(name) / "record.json").read_text(encoding="utf-8"))

    def write_json(self, relative: str, data) -> Path:
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2, default=self._plain), encoding="utf-8")
        return target

    @staticmethod
    def _plain(value):
        """
        " numpy scalars and arrays as plain JSON values
        """
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    def write_text(self, relative: str, text: str) -> Path:
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return target

    @staticmethod
    def read_resolved(path: str | Path) -> dict:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    PER_SAMPLE = ("test_nll", "test_correct", "val_nll")
    SERIES = ("val_acc", "val_ce", "test_acc", "test_ce", "temperature", "val_ce_cal", "test_ce_cal")

    def write_digest(self, relative: str = "runs_digest.jsonl") -> Path:
        """
        " One line per finished run without the per-sample arrays: small enough to commit with the results

        Each line holds the run name, its job, the trainer configuration, the wall time, the checkpoint metrics
        as columns (``epoch``, per-client mean bytes in total / up / down, validation and test metrics,
        calibration), the bytes by kind of the first two and the last checkpoint (enough for the byte model)
        and the calibrated pick; per-sample losses stay in the run folders.
        """
        runs = self.root / "runs"
        lines = []
        for record_path in sorted(runs.glob("**/record.json")):
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue                    # being written by another process
            checkpoints = record.get("checkpoints", [])
            columns = {"epoch": [c["epoch"] for c in checkpoints]}
            for direction in ("total", "up", "down"):
                columns[f"bytes_{direction}"] = [self._round(c["bytes"][direction]["mean"]) for c in checkpoints]
            for key in self.SERIES:
                if any(key in c for c in checkpoints):
                    columns[key] = [self._round(c.get(key)) for c in checkpoints]
            kinds = {str(c["epoch"]): self._round(c.get("bytes_by_kind", {}))
                     for c in checkpoints[:2] + checkpoints[-1:]}
            calibrated = {k: self._round(v) for k, v in (record.get("calibrated") or {}).items() if k not in self.PER_SAMPLE}
            extra = record.get("extra", {})
            lines.append(json.dumps(dict(name=record_path.parent.relative_to(runs).as_posix(), job=extra.get("job"),
                                         config=record.get("config"), wall_seconds=self._round(extra.get("wall_seconds")),
                                         checkpoints=columns, bytes_by_kind=kinds, calibrated=calibrated),
                                    default=self._plain))
        target = self.root / relative
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return target

    @staticmethod
    def _round(value):
        if isinstance(value, float):
            return float(f"{value:.6g}")
        if isinstance(value, dict):
            return {k: RunStore._round(v) for k, v in value.items()}
        return value
