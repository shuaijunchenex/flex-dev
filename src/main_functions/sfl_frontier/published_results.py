"""Read the two published ICDCS27 extension bundles without granting training reuse."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
import gzip
import hashlib
import json

from .camera_results import REPO, CameraExperiment, _sample_count, _valid_round


_PACK = REPO / "src/test/icdcs27"


def registered_history_config(task: dict, *, roles=None):
    """Reconstruct the pre-migration extension fingerprint with only the registered path changes."""
    path = _PACK / task["yaml"]
    if roles is None:
        roles, _ = CameraExperiment.resolve_roles(path)
    else:
        roles = deepcopy(roles)
    current = CameraExperiment.from_roles(path, **roles)
    if current.fingerprint != task["config_sha256"]:
        raise ValueError("Current experiment differs from the registered configuration")
    for role in roles.values():
        loader = role.get("data_loader", {})
        cache = role.get("cache", {})
        for section, key, prefix in ((loader, "assignment_manifest", "src/test/"),
                                     (loader, "condition_manifest", "src/test/"),
                                     (loader, "cache_dir", "../chatgpt_output/"),
                                     (cache, "root", "../chatgpt_output/")):
            value = section.get(key, "")
            if value.startswith(prefix + "icdcs27/"):
                section[key] = value.replace(prefix + "icdcs27/", prefix + "icdcs27_ext_v1/", 1)
    old = CameraExperiment.from_roles(path, **roles)
    legacy = task["yaml"]
    if task["group"] == "N3":
        legacy = legacy.replace("experiment/caltech_camera_traps/", "experiment/cct20/", 1)
    if (old.fingerprint != task["legacy_config_sha256"]
            or task["legacy_yaml"] != "src/test/icdcs27_ext_v1/" + legacy):
        raise ValueError("Historical configuration mismatch")
    return old


def _check_quotas(loader: dict, manifest: dict, entry: dict, counts: dict) -> None:
    """The 2026-12-20 N1/N4 logs recorded counts, but no per-image training owners."""
    if loader["assignment_manifest"] != manifest["client_partition"]["manifest"]:
        raise ValueError("Unexpected historical quota manifest")
    raw = (REPO / "src/test/icdcs27/partitions/domainnet_quotas.csv").read_bytes()
    selector = loader["assignment_filter"]
    if (hashlib.sha256(raw).hexdigest() != loader["assignment_sha256"]
            or manifest["client_partition"]["sha256"] != loader["assignment_sha256"]
            or entry["partition_policy"] != loader["partition_policy"]
            or entry["partition_seed"] != selector["partition_seed"]
            or entry["manifest_layout"] != selector["layout"] or entry["replicate"] != selector["replicate"]):
        raise ValueError("Published partition disagrees with the registered quota manifest")
    rows = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    expected = {r["client_id"]: int(r["n_train"]) for r in rows
                if all(r[key] == str(value) for key, value in selector.items())}
    if counts != expected or sum(counts.values()) != loader["expected_train_count"]:
        raise ValueError("Published client counts disagree with the training quotas")


def read_published_run(task_id: str) -> tuple[dict, list[dict]]:
    """Read an archived task by ID. Live runs still require full manifest evidence."""
    with (_PACK / "tasks.csv").open(encoding="utf-8-sig", newline="") as stream:
        task = next((t for t in csv.DictReader(stream) if t["task_id"] == task_id), None)
    if task is None:
        raise ValueError(f"Unknown extension task: {task_id}")
    group = task["group"]
    if group in ("N1", "N4"):
        bundle, revision, commit = "n1n4_cache_pooled_20261220", 1, "4f9dccf3"
    elif group in ("X1", "X2", "X3", "X4"):
        bundle, revision, commit = "cache_pooled_20261220", 2, "08ad49b3"
    else:
        raise ValueError(f"No published results for {task_id}")

    legacy = f"results/icdcs27_ext_v1/{bundle}"
    if task["legacy_bundle"] != legacy:
        raise ValueError(f"Unexpected published bundle for {task_id}")
    folder = REPO / "src/test/icdcs27/results/archives" / bundle
    manifest = json.loads((folder / "manifest.json").read_bytes())
    entry = next((r for r in manifest["runs"] if r["run"] == task_id), None)
    config = registered_history_config(task)
    path = folder / "raw_jsonl" / f"{task_id}.jsonl.gz"
    if (manifest["revision"] != revision or manifest["source_checkout_commit"].split()[0] != commit
            or not entry or entry["group"] != group or entry["status"] != "completed"
            or entry["result_jsonl"] != f"{legacy}/raw_jsonl/{path.name}" or entry["config"] != task["legacy_yaml"]
            or entry["config_sha256"] != config.fingerprint
            or entry["evaluated_round_count"] != config.rounds or entry["train_seed"] != config.seed):
        raise ValueError(f"{task_id}: published manifest or configuration mismatch")

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != config.rounds:
        raise ValueError(f"{task_id}: expected {config.rounds} archived rounds")
    first = rows[0]
    run = task["yaml"].removeprefix("experiment/").removesuffix(".yaml")
    if (first["config_sha256"] != config.fingerprint or first["run"] != run
            or not first["experiment"].replace("\\", "/").endswith(f"/{task_id}/{task['yaml']}")):
        raise ValueError(f"{task_id}: published record identity mismatch")
    samples = first["samples"]
    counts = samples["train_counts"]
    clients = set(counts)
    count = _sample_count(samples)
    per_split = 887 if task["dataset"] == "domainnet10" else 520
    if (Counter(samples["evaluation_split"]) != {"val": per_split, "test": per_split}
            or len(set(samples["evaluation_ids"])) != count or len(counts) != int(task["clients"])
            or any(not _valid_round(row, i, count, clients) for i, row in enumerate(rows, 1))):
        raise ValueError(f"{task_id}: inconsistent archived samples, traffic or rounds")
    if group in ("N1", "N4"):
        _check_quotas(config.data_loader, manifest, entry, counts)
    archive = dict(task_id=task_id, bundle=bundle, revision=revision, source_commit=commit,
                   original_config=task["legacy_yaml"], current_config_sha256=task["config_sha256"],
                   acceptance=entry["acceptance"], amp_skipped_steps=entry["amp_skipped_steps"],
                   zero_update_clients=entry["zero_update_clients"],
                   missing_fields=[key for key in ("partition", "train_ids", "train_labels", "train_clients")
                                   if key not in samples])
    info = dict(samples, experiment=config.reference, run=first["run"], seed=config.seed, rounds=config.rounds,
                data_loader=config.data_loader, sync_bytes_per_value=config.sync_bytes_per_value,
                config_sha256=config.fingerprint, precision=first["precision"], archive=archive)
    return info, rows
