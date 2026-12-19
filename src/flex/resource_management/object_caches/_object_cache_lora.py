"""Unmerged LoRA working models for FedIT and rank-adaptive strategies."""
from ._object_cache_full_model import ObjectCache_FullModel
from ..resource_manager_args import UnsupportedResources


class ObjectCache_LoRA(ObjectCache_FullModel):
    def create_model_pool(self, template, size):
        names = {name.split(".")[-1] for name, _ in template.named_parameters()}
        if not {"lora_A", "lora_B"}.issubset(names):
            raise UnsupportedResources("LoRA training requires A and B factors")
        return super().create_model_pool(template, size)
