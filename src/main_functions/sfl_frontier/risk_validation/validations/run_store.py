from __future__ import annotations

import json
from pathlib import Path

import yaml


class RunStore:
    """
    " One output folder per study: ``runs/<name>/{resolved.yaml, record.json}`` plus summaries.

    A run whose ``record.json`` exists is never repeated, so a study can be resumed by running
    it again. ``resolved.yaml`` holds every section the run used and can be replayed on its own.
    Folders written before the experiments had descriptive names (``v1`` .. ``v5``) are renamed on
    opening, so an older study resumes with its finished runs.
    """

    LEGACY_NAMES = {"v1": "estimator_recovery", "v2": "real_data_check", "v3": "frontier_pilot",
                    "v4": "theory_match", "v5": "pretraining_overlap"}

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._rename_legacy()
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
