from __future__ import annotations

from ._vision_split_client import VisionSplitClientStrategy


class VisionSplitLoRAClientStrategy(VisionSplitClientStrategy):
    """Synchronize the trainable pointwise adapters on a common frozen backbone."""

    sync_contents = "front_lora_ab"
    sync_full_state = False

    def sync_state(self, model):
        state = {name: p.detach() for name, p in model.front.named_parameters(prefix="front")
                 if p.requires_grad}
        if not state or any(not key.endswith((".lora_A", ".lora_B")) for key in state):
            raise ValueError("SplitLoRA requires trainable front A/B factors and a frozen backbone")
        return state
