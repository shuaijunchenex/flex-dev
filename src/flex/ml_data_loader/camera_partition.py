"""Apply checked camera manifests to a fixed sample order, without altering evaluation rows."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from flex.ml_utils.path_utils import PathUtils
from .image_benchmark_data import _file_digest, content_hash


# ICDCS27 D, ICCV19 numbered images, split seed 0, at most 120 images per cell.
# The mislabeled reconstruction has identical counts but different sample IDs.
DOMAINNET10_COHORT_SHA256 = "b94ef0cab463ada580087ab18d236b95dfe2ea112206afbcf2cbc241b371a4ef"
# Native evaluation frames for the registered ICDCS27 ten-location sequence mix.
CCT20_EVAL_COUNTS = {"cis_val": 2489, "cis_test": 14646, "trans_test": 21488}


def image_content_digest(records):
    """Folder catalogs identify paths, so bind new caches to the actual selected files too."""
    rows = []
    for record in records:
        image = record.image
        if isinstance(image, (str, Path)):
            digest = _file_digest(Path(image))
        else:
            digest = content_hash((image.shape, str(image.dtype), sha256(image.tobytes()).hexdigest()))
        rows.append((record.sample_id, record.label, digest))
    return content_hash(rows)


def _check(config, **expected):
    for key, value in expected.items():
        actual = config.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Expected {key}={value!r}, got {actual!r}")


def read_partition(config, condition):
    """Validate the unmodified CSV bytes and select one layout before consulting any capture cache."""
    policy = config.get("partition_policy")
    version = config.get("partition_version")
    _check(config, base_clients="per_domain")
    if version != "icdcs27_v2":
        _check(config, partition_version="icdcs27_ext_v1")
    elif policy not in ("common_half", "domain_joint_quota", "domain_label_quota"):
        raise ValueError(f"Unsupported v2 partition_policy: {policy!r}")
    if condition != "clean" or config.get("train_fraction", 1) != 1:
        raise ValueError("Camera manifests require a clean base and the full training cohort")
    prefix = "assignment"
    if policy in ("domain_joint_quota", "common_half"):
        _check(config, partition_version="icdcs27_v2", split="cell")
        keys = {"layout", "replicate", "partition_seed", "split_seed"}
        if policy == "domain_joint_quota":
            _check(config, catalog="domainnet10", limit=120, clients_per_domain=16,
                   within_class_sort="sha256_utf8_asc", client_order="lexicographic",
                   within_class_key="icdcs27_v2|{replicate}|{domain}|{class}|{canonical_sample_id}")
        else:
            _check(config, catalog="office_home", limit=12, split_seed=0, partition_seed=5501)
    elif policy in ("domain_label_quota", "domain_size_quota"):
        if version == "icdcs27_v2":
            # G6/G8 use the exact N1 partition with independent training seeds.
            _check(config, split_seed=0, limit=120, clients_per_domain=16)
        _check(config, catalog="domainnet10", split="cell", within_class_sort="sha256_utf8_asc",
               client_order="lexicographic",
               within_class_key="icdcs27_ext_v1|{replicate}|{domain}|{class}|{canonical_sample_id}")
        keys = {"layout", "replicate", "partition_seed"}
    elif policy == "per_domain_corruption":
        _check(config, catalog="office_home", split="cell", clients_per_domain=1,
               condition_split="train", evaluation_condition="clean")
        prefix = "condition"
        keys = {"bundle", "rotation", "scope", "partition_seed"}
    elif policy == "whole_sequence_mix":
        _check(config, catalog="cct20", split="native", sequence_hash="sha256_utf8_train_cluster",
               preserve_native_evaluation=True)
        keys = {"partition_seed"}
    else:
        raise ValueError(f"Unsupported camera partition_policy: {policy!r}")

    selector = config.get(f"{prefix}_filter")
    seed = config.get("partition_seed")
    if (not isinstance(selector, dict) or set(selector) != keys
            or type(seed) is not int or selector.get("partition_seed") != seed):
        raise ValueError(f"Invalid {prefix}_filter for {policy} and partition_seed={seed}")
    if "split_seed" in keys:
        _check(config, split_seed=selector["split_seed"])
    filename = config.get(f"{prefix}_manifest")
    if not filename:
        raise ValueError(f"Missing {prefix}_manifest for {policy}")
    path = Path(PathUtils.resolve_path(filename))
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != config.get(f"{prefix}_sha256"):
        raise ValueError(f"{path}: {prefix}_sha256 mismatch, got {digest}")
    table = csv.DictReader(data.decode("utf-8").splitlines())
    fields = table.fieldnames or []
    if not keys.issubset(fields) or len(fields) != len(set(fields)):
        raise ValueError(f"{path}: invalid manifest header")
    rows = [row for row in table if all(row[key] == str(val) for key, val in selector.items())]
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: missing or malformed rows for {selector}")
    return rows, dict(policy=policy, version=config["partition_version"], manifest_sha256=digest,
                      filter=dict(selector), partition_seed=seed)


def common_half(config, split, manifest):
    """Select four of eight Office-Home training IDs per cell, independently of client count."""
    from .camera_split import CameraSplit

    rows, info = manifest
    _check(info["filter"], layout="office_half", replicate=1)
    domains = {"art", "clipart", "product", "real_world"}
    if len(rows) != len(domains) or {r["domain"] for r in rows} != domains:
        raise ValueError("Expected one Office-Home subset rule per domain")
    for row in rows:
        _check(row, classes="65", full_per_class="8", keep_per_class="4")
    cells = defaultdict(list)
    keep = set()
    for i, kind in enumerate(split["split"]):
        if kind == "train":
            cells[split["domains"][i], split["labels"][i]].append(i)
        else:
            keep.add(i)
    if set(cells) != {(d, c) for d in domains for c in range(65)} or any(len(v) != 8 for v in cells.values()):
        raise ValueError("Expected 8 training images per Office-Home domain/class")

    def rank(i):
        return sha256(f"{info['partition_seed']}|{split['ids'][i]}".encode("utf-8")).digest()

    for indices in cells.values():
        keep.update(sorted(indices, key=rank)[:4])
    indices = sorted(keep)
    subset = {key: [values[i] for i in indices] for key, values in split.items()}
    info["full_cohort_sha256"] = _cohort(split)
    # Dealing a shorter training set consumes fewer RNG draws. Preserve the full-set evaluation routing.
    args = config["base_clients"], config["clients_per_domain"], config["split_seed"]
    clients = CameraSplit.assign_clients(subset, *args)
    original = CameraSplit.assign_clients(split, *args)
    for j, i in enumerate(indices):
        if split["split"][i] != "train":
            clients[j] = original[i]
    return subset, clients


def _joint_layout(config, selector):
    """Match the selected row block to its experiment parameters."""
    p, split = selector["replicate"], selector["split_seed"]
    layout = selector["layout"]
    if type(p) is not int or not 1 <= p <= 8 or type(split) is not int or split not in (0, 17, 29):
        raise ValueError("Invalid joint quota indices")
    size, _, label = layout.partition("_")
    if layout not in ("shuffle", "long_tail"):
        if size not in ("uniform", "q60", "q65", "q70") or label not in ("a1", "a01", "balanced"):
            raise ValueError("Invalid joint quota layout")
    _check(config, partition_seed=(split or 6) * 100 + p,
           dirichlet_alpha={"a1": 1.0, "a01": 0.1}.get(label),
           high_group_fraction={"q60": 0.60, "q65": 0.65, "q70": 0.70}.get(size))
    if size.startswith("q"):
        _check(config, high_clients_per_domain=8)


def _assign_quotas(config, rows, catalog, split, train, clients):
    selector = config["assignment_filter"]
    replicate = selector["replicate"]
    layout = selector["layout"]
    label_skew = config["partition_policy"] == "domain_label_quota"
    if config["partition_policy"] == "domain_joint_quota":
        _joint_layout(config, selector)
    elif type(replicate) is not int or replicate not in (1, 2, 3):
        raise ValueError("Expected replicate 1, 2 or 3")
    elif label_skew:
        _check(config, partition_seed=5100 + replicate)
        layout = {1.0: "N1-a1", 0.1: "N1-a01"}.get(config.get("dirichlet_alpha"))
    else:
        _check(config, partition_seed=5400 + replicate)
        layout = {0.6: "N4-60", 0.7: "N4-70"}.get(config.get("high_group_fraction"))
    if not layout or selector["layout"] != layout:
        raise ValueError("Quota layout does not match the configured skew")
    capacities = Counter(clients[train])
    quotas = {row["client_id"]: row for row in rows}
    if len(quotas) != len(rows) or set(quotas) != set(capacities):
        raise ValueError("Quota clients must match the base training clients exactly once")

    by_domain, cells = defaultdict(list), defaultdict(list)
    for i in train:
        domain = split["domains"][i]
        label = catalog.classes[split["labels"][i]]
        cells[domain, label].append(i)
    preserve_capacity = label_skew or layout.startswith("uniform_") or layout == "shuffle"
    for owner in sorted(quotas):
        row = quotas[owner]
        domain = row["domain"]
        values = [int(row[label]) for label in catalog.classes]
        n = int(row["n_train"])
        if (not owner.startswith(f"client.{domain}.") or n <= 0 or min(values) < 0 or sum(values) != n
                or sum(v > 0 for v in values) != int(row["n_classes"])
                or (preserve_capacity and n != capacities[owner])):
            raise ValueError(f"Invalid quota or capacity for {owner}")
        by_domain[domain].append(owner)

    for domain, owners in by_domain.items():
        if config["partition_policy"] == "domain_size_quota" or layout.startswith("q"):
            high = config.get("high_clients_per_domain")
            sizes = sorted((int(quotas[c]["n_train"]) for c in owners), reverse=True)
            if (type(high) is not int or high * 2 != len(owners) or sizes[high - 1] <= sizes[high]
                    or sum(sizes[:high]) != round(sum(sizes) * config["high_group_fraction"])):
                raise ValueError(f"Incorrect high-group capacity for {domain}")
        for label in catalog.classes:
            indices = cells[domain, label]

            def order(i):
                text = config["within_class_key"].format(
                    replicate=replicate, domain=domain, canonical_sample_id=split["ids"][i], **{"class": label})
                return sha256(text.encode("utf-8")).digest()

            indices.sort(key=order)
            start = 0
            for owner in owners:
                stop = start + int(quotas[owner][label])
                clients[indices[start:stop]] = owner
                start = stop
            if start != len(indices):
                raise ValueError(f"Quota mismatch for {domain}/{label}: expected {start}, found {len(indices)}")
    return replicate


def _rotate_conditions(config, rows, split, train, conditions):
    if len(rows) != 1:
        raise ValueError("Expected exactly one condition row")
    row = rows[0]
    seed = int(row["train_seed"])
    _check(config["condition_filter"], scope="core", rotation=seed - 1, partition_seed=5200 + seed)
    _check(row, val="clean", test="clean")
    domains = {"art", "clipart", "product", "real_world"}
    counts = Counter(split["domains"][i] for i in train)
    if set(counts) != domains or len(set(counts.values())) != 1:
        raise ValueError(f"Expected equal training counts in all four Office-Home domains, got {counts}")
    allowed = {"N2-noise": {"clean", "noise:1", "noise:3", "noise:5"},
               "N2-types": {"clean", "noise:5", "blur:5", "lowlight:5"}}
    if seed not in (1, 2, 3) or {row[d] for d in domains} != allowed.get(row["bundle"]):
        raise ValueError("Invalid Office-Home rotation")
    for i in train:
        conditions[i] = row[split["domains"][i]]
    return seed


def _mix_sequences(config, rows, split, train, clients):
    seed = config["partition_seed"] - 5300
    if seed not in (1, 2, 3):
        raise ValueError("Expected a CCT-20 partition_seed from 5301 to 5303")
    native = Counter(name for name, kind in zip(split["native_split"], split["split"], strict=True)
                     if kind != "train")
    if native != CCT20_EVAL_COUNTS:
        raise ValueError(f"CCT-20 evaluation counts changed: {native}")
    training = {split["clusters"][i] for i in train}
    if any(c in training for c, kind in zip(split["clusters"], split["split"]) if kind != "train"):
        raise ValueError("A CCT-20 sequence cannot span training and evaluation")
    lines = [f"{split['ids'][i]}|{split['labels'][i]}|{split['clusters'][i]}|{clients[i]}\n" for i in train]
    source = sha256("".join(sorted(lines)).encode("utf-8")).hexdigest()
    _check(config, source_sha256=source)
    groups = defaultdict(list)
    for i in train:
        groups[sha256(split["clusters"][i].encode("utf-8")).hexdigest()].append(i)
    _check(config, expected_sequences=len(groups))
    mapping = {row["sequence_hash"]: row for row in rows}
    if len(mapping) != len(rows) or set(mapping) != set(groups):
        raise ValueError("Expected one manifest row per complete training sequence")
    capacities = Counter(clients[train])
    for key, indices in groups.items():
        row = mapping[key]
        if (int(row["frames"]) != len(indices) or set(clients[indices]) != {row["source_client"]}
                or row["target_client"] not in capacities):
            raise ValueError(f"Invalid frames or clients for training sequence {key}")
        clients[indices] = row["target_client"]
    if Counter(clients[train]) != capacities:
        raise ValueError("Whole-sequence mix must preserve training client capacities")
    return seed


def _cohort(split):
    return content_hash(list(zip(split["ids"], split["labels"], split["split"], strict=True)))


def checked_domainnet_cohort(catalog, split, *, resampled):
    """Validate the recovered split-zero reference even for a new study split."""
    from .camera_split import CameraSplit

    reference = CameraSplit.cell_split(catalog, seed=0, limit=120) if resampled else split
    digest = _cohort(reference)
    if digest != DOMAINNET10_COHORT_SHA256:
        raise ValueError(f"DomainNet-10 cohort mismatch: expected {DOMAINNET10_COHORT_SHA256}, "
                         f"got {digest}. Check clipart/painting names, labels and split.")
    return _cohort(split) if resampled else digest


def apply_partition(config, manifest, catalog, split, base_clients):
    """Copy the native cohort. Never edit the cached CCT-20 owners or the canonical sample order."""
    rows, info = manifest
    train = [i for i, kind in enumerate(split["split"]) if kind == "train"]
    _check(config, expected_train_count=len(train))
    if not train or len(set(split["ids"])) != len(split["ids"]):
        raise ValueError("Expected nonempty training and unique sample IDs")
    clients = base_clients.copy()
    conditions = ["clean"] * len(clients)
    seed = None
    try:
        if info["policy"] == "per_domain_corruption":
            seed = _rotate_conditions(config, rows, split, train, conditions)
        elif info["policy"] == "whole_sequence_mix":
            seed = _mix_sequences(config, rows, split, train, clients)
            info["cohort_sha256"] = config["source_sha256"]
        elif info["policy"] == "common_half":
            info["cohort_sha256"] = _cohort(split)
        else:
            info["cohort_sha256"] = checked_domainnet_cohort(
                catalog, split, resampled=info["version"] == "icdcs27_v2" and bool(config["split_seed"]))
            seed = _assign_quotas(config, rows, catalog, split, train, clients)
    except KeyError as exc:
        raise ValueError(f"Missing manifest field {exc} for {info['filter']}") from exc
    if info["version"] == "icdcs27_ext_v1":
        info["train_seed"] = seed
    info.update(assignment_sha256=content_hash([(split["ids"][i], str(clients[i])) for i in train]),
                condition_sha256=content_hash(list(zip(split["ids"], conditions))))
    return clients, conditions, info
