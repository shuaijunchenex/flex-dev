from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flex.ml_utils.key_value_args import KeyValueArgs


@dataclass
class DecompositionArgs(KeyValueArgs):
    """
    " Decomposition arguments, read from the ``decomposition`` yaml section.

    ``synthetic`` configures the task with known terms (V1); ``fitter`` the MLP estimator used
    on vector data; ``bootstrap`` and ``ci`` the resampling of seeds and image clusters.
    """
    synthetic: dict | None = None
    fitter: dict | None = None
    bootstrap: int = 1000
    ci: float = 0.95

    def __init__(self, config_dict: dict[str, Any] | None = None, is_clone_dict=False):
        super().__init__(config_dict, is_clone_dict)
        if config_dict is not None and "decomposition" in config_dict:
            self.set_args(config_dict["decomposition"], is_clone_dict)

        self.synthetic = dict(self.get("synthetic", None) or {})
        self.fitter = dict(self.get("fitter", None) or {})
        self.bootstrap = int(self.get("bootstrap", 1000))
        self.ci = float(self.get("ci", 0.95))
        return
