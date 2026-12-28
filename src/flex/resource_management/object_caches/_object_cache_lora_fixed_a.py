"""FFA-LoRA working copies keep the shared A factors frozen."""
from ._object_cache_lora import ObjectCache_LoRA


class ObjectCache_LoRAFixedA(ObjectCache_LoRA):
    @staticmethod
    def create_model(template, device):
        from ...fed_strategy.client_strategy_impl._ffa_lora_client import is_lora_a_key

        model = ObjectCache_LoRA.create_model(template, device)
        for name, parameter in model.named_parameters():
            if is_lora_a_key(name):
                parameter.requires_grad_(False)
        return model
