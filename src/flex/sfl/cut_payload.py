from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class TextCutPayload:
    """Token hidden states and the unexpanded attention mask crossing a text split."""

    hidden_states: torch.Tensor
    attention_mask: torch.Tensor

    def __post_init__(self) -> None:
        if self.hidden_states.ndim != 3 or self.attention_mask.shape != self.hidden_states.shape[:2]:
            raise ValueError("Expected text hidden_states [batch, tokens, hidden] and attention_mask [batch, tokens].")

    def to(self, *args, **kwargs) -> TextCutPayload:
        hidden_states = self.hidden_states.to(*args, **kwargs)
        attention_mask = self.attention_mask.to(device=hidden_states.device)
        return TextCutPayload(hidden_states, attention_mask)

    def detach(self) -> TextCutPayload:
        return TextCutPayload(self.hidden_states.detach(), self.attention_mask.detach())
