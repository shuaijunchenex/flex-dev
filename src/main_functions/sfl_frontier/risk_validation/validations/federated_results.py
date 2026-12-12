from __future__ import annotations

from pathlib import Path

import torch
import yaml

from flex.ml_utils.communication import ByteMeter
from flex.ml_data_loader.client_data_bundle import ClientDataBundle
from flex.ml_utils.analysis.training_record import TrainingRecord

from main_functions.sfl_frontier.camera_results import CameraExperiment, REPO, read_run, records_path


class FederatedResults:
    """
    " Federated-learning runs of the baseline in ``src/test/sfl/fl_baseline``, read as split-learning records.

    The baseline runs on its own (one experiment yaml per run, the federated framework); its results live in
    ``<root>/<study>/<condition>/<op>/lr<lr>/seed<seed>/seed<seed>.jsonl`` and its selected
    learning rates in learning_rates.yaml. A run is accepted only if its evaluation samples are exactly the
    study's validation and test samples in the study's order, weighted as the study weights them (the weights
    its learning rate was selected with), and its clients are the study's clients; every round becomes one
    checkpoint (per-client bytes, validation and test metrics, per-sample test results).
    """

    def __init__(self, root: str | Path, learning_rates: str | Path, study: str, split: dict):
        self.root, self.study, self.split = Path(root), study, split
        self.learning_rates = yaml.safe_load(Path(learning_rates).read_text(encoding="utf-8"))["learning_rates"][study]
        return

    @staticmethod
    def run_name(study: str, condition: str, op: str, lr: float, seed: int) -> str:
        """
        " The baseline's run folder (``generate_configs.run_name``)
        """
        return f"{study}/{condition.replace(':', '-')}/{op}/lr{lr:g}/seed{seed}"

    def folder(self, op: str, condition: str, seed: int) -> Path:
        return self.root / self.run_name(self.study, condition, op, float(self.learning_rates[op]), seed)

    def record(self, op: str, condition: str, seed: int, data: ClientDataBundle) -> dict:
        folder = self.folder(op, condition, seed)
        if not records_path(folder).is_file():
            raise FileNotFoundError(f"No federated run at {folder}: run src/test/sfl/fl_baseline/run_all.py first")
        info, rounds = read_run(folder)
        val, test = data.indices("val"), data.indices("test")
        ids = [self.split["ids"][i] for i in val.tolist() + test.tolist()]
        if info["evaluation_ids"] != ids or info["evaluation_split"] != ["val"] * len(val) + ["test"] * len(test):
            raise ValueError(f"{folder}: evaluation samples differ from the study's validation and test samples")
        if data.eval_weights is not None and not torch.allclose(
                torch.tensor(info["evaluation_weights"]), data.eval_weights[val.tolist() + test.tolist()].float(),
                atol=1e-5):
            raise ValueError(f"{folder}: its learning rate was selected with other evaluation weights (target)")
        if sorted(info["train_counts"]) != data.client_ids:
            raise ValueError(f"{folder}: clients {sorted(info['train_counts'])}, study {data.client_ids}")
        record = TrainingRecord(trainer_type="fedavg", config=dict(experiment=info["experiment"], op=op),
                                test_ids=test.tolist(), val_ids=val.tolist(),
                                test_clusters=data.clusters[test.numpy()].tolist())
        meter, n_val = ByteMeter(), len(val)
        for line in rounds:
            epoch = line["round"]
            for client, sent in line["traffic"].items():
                meter.record_round(client, epoch, up={"sync": sent["up"]}, down={"sync": sent["down"]})
            nll, correct = torch.tensor(line["nll"]), torch.tensor(line["correct"]).float()
            values = {}
            for split, rows, idx in (("val", slice(0, n_val), val), ("test", slice(n_val, None), test)):
                w = torch.ones(len(idx)) if data.eval_weights is None else data.eval_weights[idx].float()
                values[f"{split}_ce"] = float((nll[rows] * w).sum() / w.sum())
                values[f"{split}_acc"] = float((correct[rows] * w).sum() / w.sum())
            values.update(test_nll=nll[n_val:].tolist(), test_correct=correct[n_val:].int().tolist())
            kinds = meter.mean_by_kind(len(data.client_ids), upto_epoch=epoch)
            record.add_checkpoint(epoch, bytes=meter.summary(upto_epoch=epoch), bytes_by_kind=kinds, **values)
        record.bytes = meter.to_dict()
        return record.to_dict()

    def experiment_sections(self, op: str, condition: str, seed: int) -> dict:
        """
        " The sections of a run's experiment yaml, read from the repository (alias -> content)
        """
        info, _ = read_run(self.folder(op, condition, seed))
        _, sections = CameraExperiment.load(REPO / info["experiment"])
        return sections
