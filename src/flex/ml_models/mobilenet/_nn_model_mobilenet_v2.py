from .mobilenet_v2_builder import MobileNetV2Builder
from ..nn_model import NNModel
from ..nn_model_abc import AbstractNNModel
from ..nn_model_args import NNModelArgs


class NNModel_MobileNetV2(NNModel):
    """
    MobileNetV2 from torchvision
    """

    resource_cache_layers = MobileNetV2Builder.resource_cache_layers

    def __init__(self):
        super().__init__()
        self.model = None
        return

    # override
    def create_model(self, args: NNModelArgs) -> AbstractNNModel:
        super().create_model(args)

        self.model = MobileNetV2Builder.backbone(args.get("pretrained", False), args.get("weights", "DEFAULT"))
        self.model.classifier[1] = MobileNetV2Builder.classifier(
            self.model.classifier[1].in_features, args.num_classes, args.get("initialization_seed", None),
            seed_all_devices=True,
        )
        return self

    def get_template_key(self):
        return MobileNetV2Builder.get_template_key(self.model)

    # override
    def forward(self, x):
        return self.model(x)
