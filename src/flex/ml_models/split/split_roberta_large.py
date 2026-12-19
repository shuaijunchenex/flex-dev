"""RoBERTa-large sequence classifier for split learning, with optional LoRA."""
from __future__ import annotations

from .split_distilroberta import NNModel_SplitDistilRoBERTa


class NNModel_SplitRoBERTaLarge(NNModel_SplitDistilRoBERTa):
    """Same split and adapter layout as DistilRoBERTa; only the checkpoint and its depth differ."""

    _pretrained_name = "roberta-large"
    _default_cut = 2
    _default_config = dict(
        vocab_size=50265, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
        intermediate_size=4096, max_position_embeddings=514, type_vocab_size=1,
    )
