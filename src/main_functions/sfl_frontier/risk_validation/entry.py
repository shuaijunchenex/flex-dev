"""
Entry class of the SFL risk validation: estimator recovery, real-data check, frontier pilot, theory match and
pretraining overlap
"""
from __future__ import annotations

import copy
from pathlib import Path

from flex.ml_utils import AppEntry, console

from .validations import (DatasetBuilder, EstimatorRecovery, FrontierPilot, JobRunner, RealDataCheck, RunStore,
                          TheoryMatch)


class _LazyBuilders(dict):
    """
    " Dataset builders created on first use, so an experiment only loads the datasets it needs
    """

    def __init__(self, datasets: dict, cache_root: str, device: str, pretrained: bool):
        super().__init__()
        self.datasets, self.cache_root, self.device, self.pretrained = datasets, cache_root, device, pretrained
        return

    def __missing__(self, key):
        if key not in self.datasets:
            raise KeyError(f"Dataset '{key}' is not defined in section-dataset.yaml")
        self[key] = DatasetBuilder(self.datasets[key], self.cache_root, self.device, self.pretrained)
        return self[key]


class RiskValidationEntry(AppEntry):
    def __init__(self):
        super().__init__()
        return

    @staticmethod
    def merge(base: dict, override: dict) -> dict:
        """
        " Recursive dict merge; lists and scalars in ``override`` replace those in ``base``
        """
        out = copy.deepcopy(base)
        for key, value in (override or {}).items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = RiskValidationEntry.merge(out[key], value)
            else:
                out[key] = copy.deepcopy(value)
        return out

    def sections_for(self, combination: str, smoke: bool) -> dict:
        """
        " The combined sections of an experiment; with ``smoke`` every ``<name>_smoke`` overrides ``<name>``
        """
        sections = copy.deepcopy(self.get_app_object(combination))
        if smoke:
            for key in [k for k in sections if k.endswith("_smoke")]:
                sections[key[: -len("_smoke")]] = self.merge(sections.get(key[: -len("_smoke")], {}), sections[key])
        return {k: v for k, v in sections.items() if not k.endswith("_smoke")}

    def _runner(self, sections: dict, store: RunStore, general: dict, device: str) -> JobRunner:
        builders = _LazyBuilders(sections.get("datasets", {}), general["cache_root"], device,
                                 bool(general.get("pretrained", True)))
        return JobRunner(builders, store, sections, device)

    #override
    def run(self, device: str = "cpu"):
        general = self.get_app_object("general")["general"]
        device = general.get("device") or str(device)
        smoke = bool(general.get("smoke", False))
        store = RunStore(Path(general["output_root"]) / general["study"])
        console.out(f"Output: {store.root} (smoke: {smoke}, device: {device})")

        if general.get("replay"):
            resolved = RunStore.read_resolved(general["replay"])
            sections = dict(datasets={resolved["job"]["dataset"]: resolved["dataset"]})
            record = self._runner(sections, store, general, device).execute(resolved)
            store.save("replay/" + resolved["job"]["name"], resolved, record)
            console.out(f"Replayed {resolved['job']['name']}")
            return

        if general["experiments"] == ["single_job"]:
            # One YAML per operating point, without the pilot's historical codec and LR grid.
            sections = self.sections_for("single_job", smoke)
            job = dict(sections["job"], name=self._experiment_name)
            general = dict(general, pretrained=sections["nn_model"]["pretrained"])
            runner = self._runner(sections, store, general, device)
            if store.done(job["name"]):
                saved = store.read_resolved(store.path(job["name"]) / "resolved.yaml")
                if saved != runner.resolve(job):
                    raise ValueError(f"Configuration changed for {job['name']}. Choose a new YAML filename or study.")
            return runner.run(job)

        results = {}
        for key in general["experiments"]:
            sections = self.sections_for(key, smoke)
            store.write_json(f"{key}/sections.json", sections)
            console.out(f"======================= {key.upper()} =======================")
            if key == "estimator_recovery":
                results[key] = EstimatorRecovery(sections, store).run()
                continue
            runner = self._runner(sections, store, general, device)
            if key in ("real_data_check", "pretraining_overlap"):
                results[key] = RealDataCheck(sections, store, runner, key=key).run()
            elif key == "frontier_pilot":
                results[key] = FrontierPilot(sections, store, runner).run()
            elif key == "theory_match":
                results[key] = TheoryMatch(sections, store, runner).run()
            else:
                raise ValueError(f"Unknown experiment '{key}'")
        overview = {k: v.get("outcome", v.get("passed")) for k, v in results.items()}
        store.write_json("overview.json", overview)
        console.out(f"Overview: {overview}")
        return results
