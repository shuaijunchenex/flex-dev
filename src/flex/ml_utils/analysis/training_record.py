from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TrainingRecord:
    """Store one checkpoint per evaluation epoch for communication studies.

    Each checkpoint holds cumulative bytes up to that epoch (per-client mean and max, by
    direction), weighted CE and accuracy on validation and test, and optionally the per-sample
    test NLL and correctness in the order of ``test_ids``. With calibration every checkpoint also
    holds its temperature and calibrated validation CE, and ``calibrated`` the per-sample
    calibrated validation and test NLL of the checkpoint with the lowest calibrated validation CE.
    """
    trainer_type: str
    config: dict = field(default_factory=dict)
    test_ids: list = field(default_factory=list)
    test_clusters: list = field(default_factory=list)
    val_ids: list = field(default_factory=list)
    checkpoints: list = field(default_factory=list)
    calibrated: dict = field(default_factory=dict)     # per-sample calibrated NLL at the best calibrated epoch
    bytes: list = field(default_factory=list)
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    def add_checkpoint(self, epoch: int, **values) -> None:
        self.checkpoints.append(dict(epoch=epoch, **values))

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> TrainingRecord:
        return TrainingRecord(**data)
