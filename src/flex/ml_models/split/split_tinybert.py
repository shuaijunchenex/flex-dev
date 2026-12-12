"""TinyBERT sequence classifier for split learning, with optional LoRA."""
from collections import OrderedDict

from torch import nn

from .split_encoder import SplitEncoderClassifier


class NNModel_SplitTinyBERT(SplitEncoderClassifier):
    _pretrained_name = "prajjwal1/bert-tiny"
    _default_cut = 1
    _default_config = dict(hidden_size=128, num_hidden_layers=2, num_attention_heads=2, intermediate_size=512)

    @staticmethod
    def _classifier_type():
        from transformers import BertForSequenceClassification
        return BertForSequenceClassification

    @staticmethod
    def _head_from(source: nn.Module) -> nn.Module:
        return nn.Sequential(OrderedDict([
            ("pooler", source.bert.pooler),
            ("dropout", source.dropout),
            ("classifier", source.classifier),
        ]))
