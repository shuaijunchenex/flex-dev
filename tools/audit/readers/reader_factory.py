"""Dispatch by the runner declared in the original FedSS YAML."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from main_functions.sfl_frontier.camera_results import (
    REPO, CameraExperiment, read_run as read_camera_run, records_path,
)

from ..schema import Run
from .fl_reader import FLReader
from .one_shot_reader import OneShotReader
from .result_reader import ResultReader
from .split_reader import SplitReader


class ReaderFactory:
    readers = {"fedavg_metered": FLReader, "sfl_vision": SplitReader, "sfl_one_shot": OneShotReader}

    @classmethod
    def create(cls, roles: dict, protocol: dict | None = None) -> ResultReader:
        name = roles["runner"]["strategy"]["strategy_name"]
        if name not in cls.readers:
            raise ValueError(f"Unsupported camera runner {name!r}")
        return cls.readers[name](roles, protocol or {})


def load_roles(experiment: Path) -> dict:
    """Keep alias resolution identical to CameraExperiment.load without mutating AppEntry."""
    _, sections = CameraExperiment.load(experiment)
    combination = yaml.safe_load(experiment.read_text(encoding="utf-8"))["yaml_combination"]
    return {role: {k: v for alias in combination[role] for k, v in sections[alias].items()}
            for role in ("runner", "client_yaml", "server_yaml")}


def _sidecar(folder: Path, stem: str, name: str) -> dict | None:
    path = folder / f"{stem}.{name}.json"
    if not path.is_file():
        path = folder / f"{name}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def read_run(folder: Path, experiment: Path | None = None) -> Run:
    """Load a result folder, optionally pointing to a moved copy of the original YAML."""
    folder = Path(folder).resolve()
    if experiment is not None:
        experiment = Path(experiment).resolve()
    source = records_path(folder, experiment)
    if not source.exists() and (folder / "record.json").exists():
        raise ValueError("Legacy record.json uses different accounting and cannot enter the camera audit")
    try:
        with source.open(encoding="utf-8") as stream:
            first = json.loads(stream.readline())
        if "config_sha256" not in first:
            raise ValueError("Legacy result without a YAML fingerprint cannot enter the camera audit")
        # Reuse the training-side checks for the YAML hash, round continuity and sample count.
        info, records = read_camera_run(folder, experiment)
        experiment = experiment or (REPO / info["experiment"]).resolve()
        snapshot = _sidecar(folder, experiment.stem, "resolved")
        if snapshot is None:
            roles = load_roles(experiment)
        else:
            roles = {name: snapshot[name] for name in ("runner", "client_yaml", "server_yaml")}
        fingerprint = CameraExperiment.from_roles(experiment, **roles).fingerprint
        if fingerprint != info["config_sha256"]:
            raise ValueError("Resolved configuration differs from the original YAML fingerprint")
        protocol = _sidecar(folder, experiment.stem, "protocol") or {}
        reader = ReaderFactory.create(roles, protocol)
        method, variant = reader.identify()
        reader.validate(info, records)
        return Run(folder=folder, experiment=experiment, fingerprint=fingerprint, roles=roles, info=info,
                   method=method, variant=variant, records=records, traffic=reader.traffic(info, records),
                   protocol=protocol)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError, RuntimeError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid experiment or incomplete result in {folder}: {exc}") from exc
