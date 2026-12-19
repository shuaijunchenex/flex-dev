"""ImageNet MobileNetV2 with LoRA factors on its pointwise convolutions, for federated fine-tuning."""
from __future__ import annotations

import math

import torch

from ..nn_model import NNModel
from ..nn_model_args import NNModelArgs
from ..mobilenet.mobilenet_v2_builder import MobileNetV2Builder


class NNModel_MobileNetV2LoRA(NNModel):
    """
    " torchvision MobileNetV2 (ImageNet weights) with a new classifier and trainable LoRA factors.

    Every pointwise convolution (1x1, ungrouped) gets rank ``lora_rank_conv * rank_ratio`` factors,
    initialized like the federated CIFAR LoRA models; the pretrained weights and the BatchNorm statistics
    stay frozen, so only the factors and the classifier train. The classifier keeps torchvision's dropout.
    """

    resource_cache_layers = MobileNetV2Builder.resource_cache_layers

    def create_model(self, args: NNModelArgs):
        super().create_model(args)
        rank = round(int(args.get("lora_rank_conv", 8)) * float(args.get("rank_ratio", 1.0)))
        alpha = float(args.get("lora_alpha_conv", rank))
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("The effective rank and lora_alpha_conv must be positive")
        seed = int(args.get("initialization_seed", 42))
        # Building the model must not advance the RNG of minibatches and augmentation.
        with torch.random.fork_rng(devices=[]):
            self.model = MobileNetV2Builder.backbone(
                args.get("pretrained", True), args.get("weights", "IMAGENET1K_V2"),
            )
            self.model.requires_grad_(False)
            torch.random.default_generator.manual_seed(seed)
            self.model.classifier[1] = MobileNetV2Builder.classifier(
                self.model.classifier[1].in_features, int(args.num_classes),
            )
            for index, layer in enumerate(self.model.features):
                MobileNetV2Builder.adapt_layer(layer, index, rank, alpha, seed)
        self._lora_config = {"suffix_A": "lora_A", "suffix_B": "lora_B", "sp_suffix": "sp_aggregated",
                             "has_non_lora_params": True}
        return self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "model", None) is not None:
            self.model.features.eval()          # frozen BatchNorm statistics
        return self

    def get_template_key(self):
        return MobileNetV2Builder.get_template_key(self.model)

    def forward(self, x):
        return self.model(x)
