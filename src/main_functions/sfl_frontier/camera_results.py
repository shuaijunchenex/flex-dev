"""Read camera FL/SFL results against the experiment YAML, without creating FLEX nodes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parents[3]
_OLD_RECORDS = "rounds.jsonl"


def records_path(folder: Path, experiment: Path | None = None) -> Path:
    """The run folder mirrors the YAML stem. Prefer its named record over pre-rename results."""
    stem = experiment.stem if experiment is not None else folder.name
    named = folder / f"{stem}.jsonl"
    old = folder / _OLD_RECORDS
    return old if not named.exists() and old.is_file() else named


def result_folders(root: Path) -> list[Path]:
    """Discover current and historical runs once, ignoring unrelated JSONL summaries."""
    return sorted({p.parent for p in root.rglob("*.jsonl")
                   if p.name in (_OLD_RECORDS, f"{p.parent.name}.jsonl") and p.is_file()})


@dataclass(frozen=True)
class CameraExperiment:
    path: Path
    rounds: int
    seed: int
    data_loader: dict
    sync_bytes_per_value: int | str
    fingerprint: str

    @classmethod
    def from_roles(cls, path: Path, runner: dict, client_yaml: dict, server_yaml: dict):
        """Use the same effective roles at execution and analysis time, before node setup mutates them."""
        rounds = int(runner["general"]["training_rounds"])
        if rounds < 1 or any(int(role["general"]["training_rounds"]) != rounds
                             for role in (client_yaml, server_yaml)):
            raise ValueError(f"{path}: use the same positive training_rounds for all roles")
        strategy = runner["strategy"]
        default = 2 if strategy["strategy_name"] == "fedavg_metered" else "actual"
        width = strategy.get("bytes_per_value", default)
        width = "actual" if width is None else width
        # Logging destinations can change when a collaborator moves a run.
        roles = [{k: v for k, v in role.items() if k != "training_logger"}
                 for role in (runner, client_yaml, server_yaml)]
        payload = json.dumps([roles, width], sort_keys=True, separators=(",", ":"))
        return cls(path, rounds, int(server_yaml["general"]["seed"]), server_yaml["data_loader"],
                   width, hashlib.sha256(payload.encode()).hexdigest())

    @classmethod
    def load(cls, path: Path):
        """Resolve FedSS-style sections without registering process-global AppEntry objects."""
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        sections = {}
        for key, folder in config.items():
            if key.startswith("yaml_folder_") and key.endswith("_path"):
                for item in config[key.removesuffix("_path") + "_files"]:
                    file, alias = next(iter(item.items()))
                    section = path.parent / folder / file
                    sections[alias or section.stem] = yaml.safe_load(section.read_text(encoding="utf-8"))
        roles = {}
        for role in ("runner", "client_yaml", "server_yaml"):
            roles[role] = {}
            for alias in config["yaml_combination"][role]:
                roles[role].update(sections[alias])
        return cls.from_roles(path, **roles), sections

    @property
    def reference(self) -> str:
        return self.path.relative_to(REPO).as_posix() if self.path.is_relative_to(REPO) else self.path.as_posix()

    def status(self, folder: Path) -> str:
        """Only an interrupted run of this exact experiment may restart in place."""
        if (folder / "manifest.json").exists():
            return "legacy"
        path = records_path(folder, self.path)
        if not path.is_file() or not path.stat().st_size:
            return "todo"
        index = 0
        try:
            with path.open(encoding="utf-8") as stream:
                for index, line in enumerate(stream, 1):
                    row = json.loads(line)
                    if index == 1:
                        if row.get("config_sha256") != self.fingerprint:
                            return "conflict"
                        count = _sample_count(row["samples"])
                    if index > self.rounds or not _valid_round(row, index, count):
                        return "invalid"
        except (KeyError, ValueError, TypeError, AttributeError):
            return "invalid"
        return "done" if index == self.rounds else "todo"


def _sample_count(samples: dict) -> int:
    count = len(samples["evaluation_ids"])
    if len(samples["evaluation_weights"]) != count or len(samples["evaluation_split"]) != count:
        raise ValueError("Inconsistent evaluation sample IDs, weights and splits")
    return count


def _valid_round(row: dict, index: int, count: int) -> bool:
    return (row["round"] == index and len(row["nll"]) == len(row["correct"]) == count
            and isinstance(row["traffic"], dict))


def read_run(folder: Path, experiment: Path | None = None) -> tuple[dict, list[dict]]:
    """Results keep the observed data order once. YAML owns the run settings.

    Old folders remain readable for analysis, never for automatic reuse.
    """
    records = records_path(folder, experiment)
    rows = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise RuntimeError(f"No completed rounds at {folder}")
    first = rows[0]
    if "config_sha256" not in first:
        info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    else:
        config, _ = CameraExperiment.load(experiment or REPO / first["experiment"])
        if first["config_sha256"] != config.fingerprint:
            raise ValueError(f"Experiment YAML changed for {folder}. Use the original YAML or a new output folder.")
        info = dict(first["samples"], experiment=config.reference, run=first["run"],
                    seed=config.seed, data_loader=config.data_loader,
                    rounds=config.rounds, sync_bytes_per_value=config.sync_bytes_per_value,
                    config_sha256=config.fingerprint)
        if "precision" in first:
            info["precision"] = first["precision"]
    if len(rows) != info["rounds"]:
        raise RuntimeError(f"{folder}: expected {info['rounds']} rounds, found {len(rows)} records")
    count = _sample_count(info)
    if any(not _valid_round(row, i, count) for i, row in enumerate(rows, 1)):
        raise ValueError(f"{folder}: invalid round order or per-sample results")
    return info, rows
