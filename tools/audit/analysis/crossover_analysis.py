"""Compare actual split costs with a validation-selected FL reference at the same target."""
from __future__ import annotations


def observed_crossovers(targets: list[dict]):
    references = {(r["target"], r["group"]): r for r in targets
                  if r["scope"] == "method" and r["group"] in ("fedit", "ffa_lora")}
    for split in targets:
        if split["scope"] != "op" or split["family"] != "SFL":
            continue
        for method in ("fedit", "ffa_lora"):
            ref = references.get((split["target"], method))
            if not ref:
                continue
            row = dict(target=split["target"], consecutive=split["consecutive"], op=split["op"],
                       reference=method, reference_op=ref.get("op"), split_status=split["status"],
                       reference_status=ref["status"], status="unreached")
            if split["status"] == ref["status"] == "reached":
                a, b = split["kib_per_sample"], ref["kib_per_sample"]
                row.update(status="compared", split_epoch=split["epoch"], reference_epoch=ref["epoch"],
                           round_ratio=split["epoch"] / ref["epoch"], split_kib_per_sample=a,
                           reference_kib_per_sample=b, cost_ratio=a / b if b else None,
                           saving_kib_per_sample=b - a)
            yield row
