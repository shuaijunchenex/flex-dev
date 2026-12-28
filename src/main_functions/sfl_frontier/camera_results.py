"""Read camera FL/SFL results against the experiment YAML, without creating FLEX nodes."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parents[3]
_OLD_RECORDS = "rounds.jsonl"


class _ConfigConflict(ValueError):
    """The owner of this result folder has a different effective YAML."""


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
    one_shot: bool = False
    cross_condition: str | None = None
    num_classes: int | None = None
    protocol: dict | None = None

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
        cross = server_yaml.get("model_evaluator", {}).get("cross_condition")
        if cross is not None and strategy["strategy_name"] != "sfl_one_shot":
            raise ValueError("cross_condition is available only for camera uploads")
        loader = server_yaml["data_loader"]
        model = server_yaml.get("nn_model", {})
        protocol = None
        if _verified_domains(loader):
            if strategy["strategy_name"] == "sfl_one_shot":
                protocol = dict(upload=client_yaml["upload"], wire_dtype=strategy["wire_dtype"],
                                server_epochs=rounds, upload_rounds=1)
            elif strategy["strategy_name"] == "sfl_vision":
                protocol = dict(cut=model["split_cut"], cut_compression=server_yaml.get("cut_compression"),
                                wire_dtype=strategy["wire_dtype"])
        return cls(path, rounds, int(server_yaml["general"]["seed"]), loader,
                   width, hashlib.sha256(payload.encode()).hexdigest(), strategy["strategy_name"] == "sfl_one_shot",
                   cross, model.get("num_classes"), protocol)

    @staticmethod
    def resolve_roles(path: Path, read_yaml=None):
        """Resolve FedSS-style sections without registering process-global AppEntry objects."""
        if read_yaml is None:
            def read_yaml(source):
                return yaml.safe_load(source.read_text(encoding="utf-8"))
        config = read_yaml(path)
        sections = {}
        for key, folder in config.items():
            if key.startswith("yaml_folder_") and key.endswith("_path"):
                for item in config[key.removesuffix("_path") + "_files"]:
                    file, alias = next(iter(item.items()))
                    section = path.parent / folder / file
                    sections[alias or section.stem] = read_yaml(section)
        roles = {}
        for role in ("runner", "client_yaml", "server_yaml"):
            roles[role] = {}
            for alias in config["yaml_combination"][role]:
                roles[role].update(sections[alias])
        return roles, sections

    @classmethod
    def load(cls, path: Path):
        roles, sections = cls.resolve_roles(path)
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
        try:
            return "done" if _read_records(path, self, preview=True) else "todo"
        except _ConfigConflict:
            return "conflict"
        except (OSError, ValueError):
            return "invalid"


def _sample_count(samples: dict) -> int:
    count = len(samples["evaluation_ids"])
    if len(samples["evaluation_weights"]) != count or len(samples["evaluation_split"]) != count:
        raise ValueError("Inconsistent evaluation sample IDs, weights and splits")
    return count


def _verified_domains(loader: dict) -> bool:
    return loader.get("clients") == "per_domain" and loader.get("verify_source") is True


def _check_domain_assignment(samples: dict, loader: dict, clients: set) -> None:
    """Match CameraSplit.assign_clients and CameraImageSet.capture without importing torch."""
    per_domain = loader.get("clients_per_domain", 1)
    width = len(str(per_domain))
    expected = {f"client.{domain}" if per_domain == 1 else f"client.{domain}.{i:0{width}d}"
                for domain in loader["domains"] for i in range(1, per_domain + 1)}
    if clients != expected or ("clients" in samples and Counter(samples["clients"].values()) != Counter(expected)):
        raise ValueError("Unexpected per-domain clients")
    digests = ("source_sha256", "cohort_sha256") if loader["catalog"] == "domainnet10" else ("source_sha256",)
    for key in digests:
        if not re.fullmatch("[0-9a-f]{64}", samples.get(key, "")):
            raise ValueError(f"Missing or invalid {key}")
    pairs = list(zip(samples["train_ids"], samples["train_clients"]))
    payload = json.dumps(pairs, ensure_ascii=True, separators=(",", ":")).encode()
    if samples.get("assignment_sha256") != hashlib.sha256(payload).hexdigest():
        raise ValueError("Inconsistent assignment_sha256")


def _sample_clients(samples: dict, config: CameraExperiment) -> set | None:
    """The effective config determines required evidence, even if fields are missing."""
    loader = config.data_loader
    if loader.get("clients") == "manifest":
        partition = samples.get("partition", {})
        if partition.get("policy") != loader["partition_policy"]:
            raise ValueError("Missing or inconsistent camera partition")
        digest = loader.get("assignment_sha256") or loader.get("condition_sha256")
        if digest and partition.get("manifest_sha256") != digest:
            raise ValueError("Partition manifest does not match the experiment")
    elif not _verified_domains(loader):
        return None
    train = samples.get("train_ids")
    counts = samples.get("train_counts")
    labels, owners = samples.get("train_labels"), samples.get("train_clients")
    if (not isinstance(train, list) or not train or len(train) != len(set(train))
            or len(train) != loader.get("expected_train_count", len(train))
            or not isinstance(labels, list) or not isinstance(owners, list) or len(train) != len(labels)
            or len(train) != len(owners) or Counter(owners) != counts
            or any(type(n) is not int or n < 1 for n in counts.values())):
        raise ValueError("Inconsistent training samples or client counts")
    if any(type(label) is not int or not 0 <= label < config.num_classes for label in labels):
        raise ValueError("Out-of-range train_labels")
    evaluation = samples["evaluation_ids"]
    splits = {"val"} if loader["catalog"] == "exdark" else {"val", "test"}
    if (not isinstance(evaluation, list) or not isinstance(samples["evaluation_split"], list)
            or len(set(evaluation)) != len(evaluation)
            or any(not isinstance(sid, str) or not sid for sid in train + evaluation)
            or not set(train).isdisjoint(evaluation)
            or set(samples["evaluation_split"]) != splits):
        raise ValueError("Missing, duplicate or overlapping evaluation samples")
    weights = samples["evaluation_weights"]
    if (not isinstance(weights, list) or not all(type(w) in (int, float) and w >= 0 for w in weights)
            or not 0 < sum(weights) < math.inf):
        raise ValueError("Invalid evaluation_weights")
    if _verified_domains(loader):
        _check_domain_assignment(samples, loader, set(counts))
    return set(counts)


def _check_round(row: dict, index: int, count: int, clients: set | None, one_shot: bool = False) -> None:
    traffic = row["traffic"]
    if type(row["round"]) is not int or row["round"] != index:
        raise ValueError("Invalid round order")
    if not isinstance(traffic, dict) or (clients is not None and traffic.keys() != clients):
        raise ValueError("Invalid traffic client set")
    if len(row["nll"]) != count or len(row["correct"]) != count:
        raise ValueError("Invalid nll or correct length")
    if clients is None:
        return
    if not isinstance(row["nll"], list) or any(type(x) not in (float, int) or not math.isfinite(x) for x in row["nll"]):
        raise ValueError("Invalid nll")
    if not isinstance(row["correct"], list) or not all(type(v) is int and v in (0, 1) for v in row["correct"]):
        raise ValueError("Invalid correct flags")
    for client, sent in traffic.items():
        if any(type(sent.get(key)) is not int or sent[key] < 0 for key in ("up", "down")):
            raise ValueError(f"Invalid traffic bytes for {client}")
        if one_shot and (sent["down"] or (index == 1 and not sent["up"]) or (index > 1 and any(sent.values()))):
            raise ValueError(f"Unexpected one-shot traffic for {client}")


def _valid_round(row: dict, index: int, count: int, clients: set | None = None) -> bool:
    """Boolean interface for published archives with their own manifest validation."""
    try:
        _check_round(row, index, count, clients)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return False
    return True


def _check_protocol(records: Path, first: dict, config: CameraExperiment) -> None:
    path = records.with_suffix(".protocol.json")
    if not path.is_file():
        kind = "one-shot" if config.one_shot else "split"
        raise ValueError(f"Missing {kind} protocol: {path}")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    for field, expected in (config.protocol or {}).items():
        if type(protocol.get(field)) is not type(expected) or protocol.get(field) != expected:
            raise ValueError(f"Inconsistent {field} in {path}")
    if not config.one_shot:
        return
    by_split = protocol["by_split"]
    train = by_split["train"]
    counts = first["samples"]["train_counts"]
    if (protocol.get("training_mode") != "one_shot" or train.keys() != counts.keys()
            or any(type(train[c].get("samples")) is not int or train[c]["samples"] != n
                   or type(train[c].get("logical_upload_bytes")) is not int
                   or train[c]["logical_upload_bytes"] != first["traffic"][c]["up"]
                   for c, n in counts.items())):
        raise ValueError(f"Inconsistent one-shot upload: {path}")
    if config.protocol:
        for split, total in Counter(first["samples"]["evaluation_split"]).items():
            group = by_split[split]
            sizes = [v["samples"] for v in group.values()]
            if (group.keys() != counts.keys() or any(type(n) is not int or n < 0 for n in sizes)
                    or sum(sizes) != total):
                raise ValueError(f"Inconsistent {split} upload samples: {path}")


def weighted_top1(correct: list[int], weights: list[float]) -> float:
    if (len(correct) != len(weights) or any(v not in (0, 1) for v in correct)
            or any(w < 0 or not math.isfinite(w) for w in weights) or not sum(weights)):
        raise ValueError("Expected binary predictions with positive total weight")
    return sum(hit * w for hit, w in zip(correct, weights)) / sum(weights)


def _cross_test(records: Path, rows: list[dict], config: CameraExperiment) -> dict:
    """Verify the validation choice and bound checkpoint without loading torch weights."""
    result, checkpoint = records.with_suffix(".cross.json"), records.with_suffix(".best.pt")
    if not result.is_file() or not checkpoint.is_file():
        raise ValueError("Missing cross-condition result or checkpoint")
    cross = json.loads(result.read_text(encoding="utf-8"))
    samples = rows[0]["samples"]
    splits = samples["evaluation_split"]
    val = [i for i, split in enumerate(splits) if split == "val"]
    test = [i for i, split in enumerate(splits) if split == "test"]
    weights = samples["evaluation_weights"]
    val_weights = [weights[i] for i in val]
    for row in rows:
        if (row["val_top1"] != weighted_top1([row["correct"][i] for i in val], val_weights)
                or not all(map(math.isfinite, row["nll"]))):
            raise ValueError("Invalid validation predictions")
    best = max(rows, key=lambda row: row["val_top1"])
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if (cross["config_sha256"] != config.fingerprint or cross["checkpoint_sha256"] != digest
            or cross["best_round"] != best["round"] or cross["best_val_top1"] != best["val_top1"]
            or cross["model_sha256"] != best["model_sha256"] or len(cross["model_sha256"]) != 64
            or cross["training_condition"] != config.data_loader["condition"]
            or cross["test_condition"] != config.cross_condition or cross["test_passes"] != 1
            or cross["test_ids"] != [samples["evaluation_ids"][i] for i in test]
            or len(cross["nll"]) != len(test) or not all(map(math.isfinite, cross["nll"]))
            or cross["test_top1"] != weighted_top1(cross["correct"], [weights[i] for i in test])
            or sum(client["samples"] for client in cross["traffic"].values()) != len(test)):
        raise ValueError("Cross-condition test must restore the earliest best validation checkpoint")
    return cross


def exdark_groups(samples: dict, correct: list[int]) -> dict:
    """Compute each supported group's image count and unweighted accuracy."""
    result = {}
    for field in ("lighting", "scene", "class"):
        names = samples["evaluation_" + field]
        if len(names) != len(correct):
            raise ValueError(f"Inconsistent ExDark test groups: {field}")
        groups = result[field] = {}
        for name in sorted(set(names)):
            hits = [v for v, key in zip(correct, names) if key == name]
            groups[name] = dict(samples=len(hits), top1=sum(hits) / len(hits))
    return result


def _exdark_test(records: Path, validation: list[dict]) -> dict:
    """Reject a completed validation log without its single, restored-model test."""
    path = records.with_suffix(".test.json")
    if not path.is_file():
        raise ValueError(f"Missing ExDark test result: {path}")
    test = json.loads(path.read_text(encoding="utf-8"))
    first = validation[0]
    for split, row in (("val", first), ("test", test)):
        samples = row["samples"]
        count = _sample_count(samples)
        if (not count or samples["evaluation_split"] != [split] * count
                or samples["evaluation_weights"] != [1] * count
                or len(set(samples["evaluation_ids"])) != count
                or len(row["nll"]) != count or len(row["correct"]) != count):
            raise ValueError(f"Invalid ExDark {split} samples")
    if set(first["samples"]["evaluation_ids"]).intersection(test["samples"]["evaluation_ids"]):
        raise ValueError("ExDark validation and test sets overlap")
    if set(first["samples"].get("train_ids", [])).intersection(test["samples"]["evaluation_ids"]):
        raise ValueError("ExDark training and test sets overlap")
    for row in (*validation, test):
        if (not all(v in (0, 1) for v in row["correct"]) or not all(map(math.isfinite, row["nll"]))
                or not math.isclose(row["pooled_top1"], sum(row["correct"]) / len(row["correct"]), abs_tol=1e-7)):
            raise ValueError("Invalid ExDark pooled Top-1")
    best = max(validation, key=lambda row: row["pooled_top1"])
    if (test["config_sha256"] != first["config_sha256"] or test["test_passes"] != 1
            or test["best_round"] != best["round"] or test["best_val_top1"] != best["pooled_top1"]
            or len(best["model_sha256"]) != 64 or test["model_sha256"] != best["model_sha256"]):
        raise ValueError("ExDark test must use the earliest best validation model exactly once")
    if test["groups"] != exdark_groups(test["samples"], test["correct"]):
        raise ValueError("Inconsistent ExDark test group scores")
    return test


def read_run(folder: Path, experiment: Path | None = None) -> tuple[dict, list[dict]]:
    """Results keep the observed data order once. YAML owns the run settings.

    Old folders remain readable for analysis, never for automatic reuse.
    """
    config = CameraExperiment.load(experiment)[0] if experiment else None
    return _read_records(records_path(folder, experiment), config)


def _run_header(records: Path, first: dict, config: CameraExperiment | None):
    legacy = records.parent / "manifest.json"
    if "config_sha256" not in first and legacy.is_file():
        if config and (_verified_domains(config.data_loader) or config.data_loader.get("clients") == "manifest"):
            raise ValueError("Unverified legacy result lacks the required sample evidence")
        return json.loads(legacy.read_text(encoding="utf-8")), None, None
    if config is None:
        config, _ = CameraExperiment.load(REPO / first["experiment"])
    if first.get("config_sha256") != config.fingerprint:
        raise _ConfigConflict(f"Experiment YAML changed for {records}. Check config_sha256.")
    clients = _sample_clients(first["samples"], config)
    info = dict(first["samples"], experiment=config.reference, run=first["run"],
                seed=config.seed, data_loader=config.data_loader,
                rounds=config.rounds, sync_bytes_per_value=config.sync_bytes_per_value,
                config_sha256=config.fingerprint)
    for key in ("precision", "evaluation_dtype"):
        if key in first:
            info[key] = first[key]
    return info, config, clients


def _read_records(records: Path, config: CameraExperiment | None, *, preview: bool = False):
    """Apply the same checks to both readers. Preview keeps rows only for checkpoint selection."""
    rows = []
    index = 0
    try:
        with records.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream, 1):
                row = json.loads(line)
                if index == 1:
                    first = row
                    info, config, clients = _run_header(records, first, config)
                    count = _sample_count(info)
                    exdark = info.get("data_loader", {}).get("catalog") == "exdark"
                    cross = config is not None and config.cross_condition is not None
                    upload = config is not None and config.one_shot and (clients is not None or cross)
                if index > info["rounds"]:
                    raise ValueError("Too many rounds")
                _check_round(row, index, count, clients, upload)
                if not preview or exdark or cross:
                    rows.append(row)
        if not index or index < info["rounds"]:
            if preview:
                return None
            if not index:
                raise RuntimeError(f"No completed rounds at {records}")
            raise RuntimeError(f"{records}: expected {info['rounds']} rounds, found {index} records")
        if exdark:
            info["test"] = _exdark_test(records, rows)
        if cross:
            info["cross"] = _cross_test(records, rows, config)
        if upload or (config and config.protocol):
            _check_protocol(records, first, config)
        return info, rows
    except _ConfigConflict:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise ValueError(f"{records}, round {index}: {exc}") from exc
