"""DistilRoBERTa sequence classifier for split learning, with optional LoRA."""
from .split_encoder import SplitEncoderClassifier


class NNModel_SplitDistilRoBERTa(SplitEncoderClassifier):
    _pretrained_name = "distilroberta-base"
    _default_cut = 3
    _default_config = dict(vocab_size=50265, num_hidden_layers=6, max_position_embeddings=514, type_vocab_size=1)

    @staticmethod
    def _classifier_type():
        from transformers import RobertaForSequenceClassification
        return RobertaForSequenceClassification
