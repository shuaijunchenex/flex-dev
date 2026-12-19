from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Hashable

import torch.nn as nn

from .nn_model_args import NNModelArgs

"""
NN Model virtual class
"""

class AbstractNNModel(ABC, nn.Module):      
    # Each concrete model opts into pooling by declaring its additional safe layer types.
    resource_cache_layers: tuple[type[nn.Module], ...]

    def __init__(self):
        super().__init__()
        self._template_id = object()

        #Attr: Model args
        self._model_args: NNModelArgs

        #Attr: LoRA configuration (None if model doesn't use LoRA)
        self._lora_config: dict | None = None
        return

    @property
    def template_id(self) -> Hashable:
        """Factory construction identity. Directly constructed models start private."""
        return self._template_id

    def set_template_id(self, template_id: Hashable) -> None:
        self._template_id = template_id

    def invalidate_template(self) -> None:
        """Call after customising the model and before building the resource map."""
        self._template_id = object()

    def get_template_key(self) -> Hashable:
        """Extra model-specific behaviour evaluated when the resource map is built."""
        return ()

    @property
    def lora_config(self) -> dict | None:
        """
        " Property: LoRA configuration dict, or None if model doesn't use LoRA.
        " Fields: suffix_A, suffix_B, sp_suffix, has_non_lora_params
        """
        return self._lora_config

    @property
    def model_type(self) -> str:
        """
        " Property: Model Type(readonly)
        """
        return self._model_args.model_type

    @property
    def model_args(self) -> NNModelArgs:
        """
        " Property: Model Args(readonly)
        """
        return self._model_args

    @abstractmethod
    def create_args(self) -> NNModelArgs:
        """
        " Create model args
        """
        pass

    @abstractmethod
    def create_model(self, args: NNModelArgs) -> AbstractNNModel:
        """
        " Abstract: create model
        """
        if args is None:
            args = NNModelArgs()

        self._model_args = args
        return self

    @abstractmethod
    def forward(self, x):
        pass
