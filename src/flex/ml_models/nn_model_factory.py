from __future__ import annotations
import json

from .nn_model import AbstractNNModel, NNModelArgs


class NNModelFactory:
    """
    NN Model factory static class
    """
    @staticmethod
    def create_args(config_dict: dict|None = None, is_clone_dict=False) -> NNModelArgs:
        return NNModelArgs(config_dict, is_clone_dict)

    @staticmethod
    def get_template_id(args: NNModelArgs):
        """Capture YAML and runtime arguments, including a loader-provided vocabulary."""
        config = args.key_value_dict.data.copy()
        config.pop("share_model", None)
        fields = {k: v for k, v in vars(args).items() if not k.startswith("_") and k != "share_model"}
        try:
            return json.dumps((config, fields), sort_keys=True, allow_nan=False)
        except (TypeError, ValueError):
            # Opaque Python arguments cannot prove that two builds are equivalent.
            return object()

    @staticmethod
    def create(args: NNModelArgs) -> AbstractNNModel:
        template_id = NNModelFactory.get_template_id(args)
        model = NNModelFactory._build(args)
        if isinstance(model, AbstractNNModel):
            model.set_template_id(template_id)
        else:
            # Some legacy factories return the inner torch module directly.
            model.template_id = template_id
        return model

    @staticmethod
    def _build(args: NNModelArgs) -> AbstractNNModel:
        match args.model_type:
            case "mnist_nn_brenden":
                from .models._nn_model_mnist_nn_brenden import NNModel_MnistNNBrenden
                return NNModel_MnistNNBrenden().create_model(args)
            case "cnn_brenden":
                from .models._nn_model_cnn_brenden import NNModel_CNNBrenden
                return NNModel_CNNBrenden().create_model(args)
            case "cnn_brenden_rgb":
                from .models._nn_model_cnn_brenden import NNModel_CNNBrenden
                return NNModel_CNNBrenden().create_model(args)
            case "mnist_cnn_brenden":
                from .models._nn_model_cnn_brenden import NNModel_CNNBrenden
                return NNModel_CNNBrenden().create_model(args)
            case "mnist_cnn_brenden_rgb":
                from .models._nn_model_cnn_brenden import NNModel_CNNBrenden
                return NNModel_CNNBrenden().create_model(args)
            case "simple_lora_mlp":
                from .lora._nn_model_simple_lora_mlp import NNModel_SimpleLoRAMLP
                return NNModel_SimpleLoRAMLP().create_model(args)
            case "mnist_lora_reference_mlp":
                from .lora.rbla_problem._nn_model_mnist_lora_reference_mlp import NNModel_MNISTLoRAReferenceMLP
                return NNModel_MNISTLoRAReferenceMLP().create_model(args)
            case "florg_mlp":
                from .lora._nn_model_florg_mlp import NNModel_FlorgMLP
                return NNModel_FlorgMLP().create_model(args)
            case "capstone_mlp":
                from .models._nn_model_capstone_mlp import NNModel_CapstoneMLP
                return NNModel_CapstoneMLP().create_model(args)
            case "simple_mlp":
                from .models._nn_model_simple_mlp import NNModel_SimpleMLP
                return NNModel_SimpleMLP().create_model(args)
            case "cifar_convnet":
                from .models._nn_model_cifar_convnet import NNModel_CifarConvnet
                return NNModel_CifarConvnet().create_model(args)
            case "cifar10_cnn_brenden":
                from .models._nn_model_cifar10_cnn_brenden import NNModel_Cifar10CNNBrenden
                return NNModel_Cifar10CNNBrenden().create_model(args)
            case "cinic10_cnn_brenden":
                from .models._nn_model_cinic10_cnn import NNModel_CINIC10CNNBrenden
                return NNModel_CINIC10CNNBrenden().create_model(args)
            case "simple_lora_mlp":
                from .lora._nn_model_simple_lora_mlp import NNModel_SimpleLoRAMLP
                return NNModel_SimpleLoRAMLP().create_model(args)
            case "simple_lora_cnn":
                from .lora._nn_model_simple_lora_cnn import NNModel_SimpleLoRACNN
                return NNModel_SimpleLoRACNN().create_model(args)
            case "cifar_lora_cnn":
                from .lora._nn_model_cifar_lora_cnn import NNModel_CifarLoRACNN
                return NNModel_CifarLoRACNN().create_model(args)
            case "cifar_resnet20_lora":
                from .lora._nn_model_cifar_resnet20_lora import NNModel_CifarResNet20LoRA
                return NNModel_CifarResNet20LoRA().create_model(args)
            case "resnet18_lora":
                from .resnet.icdcs_resnet18 import NNModel_ResNet18LoRA
                return NNModel_ResNet18LoRA().create_model(args)
            case "sfl_resnet18":
                from .resnet.icdcs_resnet18 import NNModel_SplitResNet18
                return NNModel_SplitResNet18().create_model(args)
            case "sfl_resnet20_lora":
                from .split.split_resnet20 import NNModel_SplitResNet20
                return NNModel_SplitResNet20().create_model(args)
            case "sfl_mobilenetv2":
                from .split.split_mobilenetv2 import NNModel_SplitMobileNetV2
                return NNModel_SplitMobileNetV2().create_model(args)
            case "sfl_tiny_bert" | "sfl_tiny_bert_lora":
                from .split.split_tinybert import NNModel_SplitTinyBERT
                return NNModel_SplitTinyBERT(lora=args.model_type.endswith("_lora")).create_model(args)
            case "sfl_distilroberta" | "sfl_distilroberta_lora":
                from .split.split_distilroberta import NNModel_SplitDistilRoBERTa
                return NNModel_SplitDistilRoBERTa(lora=args.model_type.endswith("_lora")).create_model(args)
            case "sfl_mlp" | "sfl_mlp_lora":
                from .split.split_mlp import NNModel_SplitMLP
                return NNModel_SplitMLP().create_model(args)
            case "cifar_mobilenetv2_1x_lora":
                from .lora._nn_model_cifar_mobilenetv2_1x_lora import NNModel_CifarMobileNetV2LoRA
                return NNModel_CifarMobileNetV2LoRA().create_model(args)
            case "mobilenet_v2_lora":
                from .lora._nn_model_mobilenetv2_lora import NNModel_MobileNetV2LoRA
                return NNModel_MobileNetV2LoRA().create_model(args)
            case "cifar_shufflenetv2_05x_lora":
                from .lora._nn_model_cifar_shufflenetv2_05x_lora import NNModel_CifarShuffleNetV2LoRA
                return NNModel_CifarShuffleNetV2LoRA().create_model(args)
            case "vgg9_lora":
                from .lora._nn_model_vgg_lora_cnn import NNModel_VGG9_LoRA
                return NNModel_VGG9_LoRA().create_model(args)
            case "vgg11_lora":
                from .lora._nn_model_vgg_lora_cnn import NNModel_VGG11_LoRA
                return NNModel_VGG11_LoRA().create_model(args)
            case "cifar10_lora_vit":
                from .vit._nn_model_cifar10_lora_vit import NNModel_ViTMSLoRACIFAR10
                return NNModel_ViTMSLoRACIFAR10().create_model(args)
            case "imdb_lora_transformer":
                from .lora._nn_model_imdb_lora_transformer import NNModel_ImdbMSLoRATransformer
                return NNModel_ImdbMSLoRATransformer().create_model(args)
            case "peft_transformer":
                from .transformer.encoder_only._nn_model_peft_transformer import NNModel_PeftTransformer
                return NNModel_PeftTransformer().create_model(args)
            case "transformer_decoder_only_imdb":
                from .transformer.decoder_only._nn_model_decoder_only_imdb import NNModel_DecoderOnlyIMDB
                return NNModel_DecoderOnlyIMDB().create_model(args)
            case "transformer_encoder_only_imdb":
                from .transformer.encoder_only._nn_model_encoder_only_imdb import NNModel_EncoderOnlyIMDB
                return NNModel_EncoderOnlyIMDB().create_model(args)
            case "transformer_encode_decoder_imdb":
                from .transformer.encode_decoder._nn_model_encode_decoder_imdb import NNModel_EncodeDecoderIMDB
                return NNModel_EncodeDecoderIMDB().create_model(args)
            case "transformer_hybrid_imdb":
                from .transformer.hybrid._nn_model_hybrid_imdb import NNModel_HybridIMDB
                return NNModel_HybridIMDB().create_model(args)
            case "transformer_tiny_scratch_imdb":
                from .transformer.encoder_only._nn_model_tiny_scratch_imdb import NNModel_TinyScratchIMDB
                return NNModel_TinyScratchIMDB().create_model(args)
            case "transformer_classification":
                from .transformer.encoder_only._nn_model_transformer_classification import NNModel_TransformerClassification
                return NNModel_TransformerClassification().create_model(args)
            case "tiny_bert":
                # Alias for a small transformer-based classifier using prajjwal1/bert-tiny
                if not getattr(args, "pretrained_model", None):
                    args.pretrained_model = "prajjwal1/bert-tiny"
                from .transformer.encoder_only._nn_model_transformer_classification import NNModel_TransformerClassification
                return NNModel_TransformerClassification().create_model(args)
            case "tiny_bert_lora":
                # TinyBERT with custom LoRA layers (MSLoRALinear / MSEmbedding)
                if not getattr(args, "pretrained_model", None):
                    args.pretrained_model = "prajjwal1/bert-tiny"
                from .lora._nn_model_tinybert_lora import NNModel_TinyBERTLoRA
                return NNModel_TinyBERTLoRA().create_model(args)
            case "roberta_large_lora":
                # RoBERTa-large with custom LoRA layers (MSLoRALinear)
                if not getattr(args, "pretrained_model", None):
                    args.pretrained_model = "roberta-large"
                from .lora._nn_model_roberta_large_lora import NNModel_RoBERTaLargeLoRA
                return NNModel_RoBERTaLargeLoRA().create_model(args)
            case "distilroberta_lora":
                # DistilRoBERTa-base with custom LoRA layers (MSLoRALinear)
                if not getattr(args, "pretrained_model", None):
                    args.pretrained_model = "distilroberta-base"
                from .lora._nn_model_distilroberta_lora import NNModel_DistilRoBERTaLoRA
                return NNModel_DistilRoBERTaLoRA().create_model(args)
            case "qwen2_5_0_5b_lora":
                # Qwen2.5-0.5B with custom LoRA layers (MSLoRALinear)
                if not getattr(args, "pretrained_model", None):
                    args.pretrained_model = "Qwen/Qwen2.5-0.5B"
                from .lora._nn_model_qwen2_5_0_5b_lora import NNModel_Qwen2_5_0_5BLoRA
                return NNModel_Qwen2_5_0_5BLoRA().create_model(args)
            case "decoder_lm" | "decoder_lm_lora":
                # Any HF decoder-only LLM; set pretrained_model in the YAML
                from .lora._nn_model_decoder_lm_lora import NNModel_DecoderLMLoRA
                return NNModel_DecoderLMLoRA(lora=args.model_type.endswith("_lora")).create_model(args)
            case "llama3_2_1b" | "llama3_2_1b_lora":
                from .lora._nn_model_decoder_lm_lora import NNModel_DecoderLMLoRA
                return NNModel_DecoderLMLoRA(lora=args.model_type.endswith("_lora"),
                                             pretrained_name="meta-llama/Llama-3.2-1B").create_model(args)
            case "qwen2_5_3b" | "qwen2_5_3b_lora":
                from .lora._nn_model_decoder_lm_lora import NNModel_DecoderLMLoRA
                return NNModel_DecoderLMLoRA(lora=args.model_type.endswith("_lora"),
                                             pretrained_name="Qwen/Qwen2.5-3B").create_model(args)
            case "llama3_1_8b" | "llama3_1_8b_lora":
                from .lora._nn_model_decoder_lm_lora import NNModel_DecoderLMLoRA
                return NNModel_DecoderLMLoRA(lora=args.model_type.endswith("_lora"),
                                             pretrained_name="meta-llama/Llama-3.1-8B").create_model(args)
            case "sfl_decoder_lm" | "sfl_decoder_lm_lora":
                from .split.split_decoder_lm import NNModel_SplitDecoderLM
                return NNModel_SplitDecoderLM(lora=args.model_type.endswith("_lora")).create_model(args)
            case "sfl_qwen2_5_0_5b" | "sfl_qwen2_5_0_5b_lora":
                from .split.split_decoder_lm import NNModel_SplitDecoderLM
                return NNModel_SplitDecoderLM(lora=args.model_type.endswith("_lora"),
                                              pretrained_name="Qwen/Qwen2.5-0.5B").create_model(args)
            case "sfl_llama3_2_1b" | "sfl_llama3_2_1b_lora":
                from .split.split_decoder_lm import NNModel_SplitDecoderLM
                return NNModel_SplitDecoderLM(lora=args.model_type.endswith("_lora"),
                                              pretrained_name="meta-llama/Llama-3.2-1B").create_model(args)
            case "sfl_qwen2_5_3b" | "sfl_qwen2_5_3b_lora":
                from .split.split_decoder_lm import NNModel_SplitDecoderLM
                return NNModel_SplitDecoderLM(lora=args.model_type.endswith("_lora"),
                                              pretrained_name="Qwen/Qwen2.5-3B").create_model(args)
            case "sfl_llama3_1_8b" | "sfl_llama3_1_8b_lora":
                from .split.split_decoder_lm import NNModel_SplitDecoderLM
                return NNModel_SplitDecoderLM(lora=args.model_type.endswith("_lora"),
                                              pretrained_name="meta-llama/Llama-3.1-8B").create_model(args)
            case "sfl_roberta_large" | "sfl_roberta_large_lora":
                from .split.split_roberta_large import NNModel_SplitRoBERTaLarge
                return NNModel_SplitRoBERTaLarge(lora=args.model_type.endswith("_lora")).create_model(args)
            case "mnist_mlp" | "mnist_lora_mlp":
                from .lora._nn_model_mnist_lora_mlp import NNModel_MnistLoRAMLP
                return NNModel_MnistLoRAMLP(lora=args.model_type == "mnist_lora_mlp").create_model(args)
            case "mnist_vit" | "mnist_lora_vit":
                from .vit._nn_model_mnist_lora_vit import NNModel_MnistLoRAViT
                return NNModel_MnistLoRAViT(lora=args.model_type == "mnist_lora_vit").create_model(args)
            case "vit_tiny" | "vit_tiny_lora":
                # ImageNet-21k pretrained ViT-Ti/16 (5.7M); override pretrained_model for other HF ViTs
                from .vit._nn_model_hf_vit_lora import NNModel_HFViTLoRA
                return NNModel_HFViTLoRA(lora=args.model_type.endswith("_lora")).create_model(args)
            case "transformer_decoder_classification":
                from .transformer.decoder_only._nn_model_decoder_only_classification import NNModel_DecoderOnlyClassification
                return NNModel_DecoderOnlyClassification().create_model(args)
            case "transformer_encode_decoder_classification":
                from .transformer.encode_decoder._nn_model_encode_decoder_classification import NNModel_EncodeDecoderClassification
                return NNModel_EncodeDecoderClassification().create_model(args)
            case "thin_mobilenet":
                from .mobilenet._nn_model_thin_mobilenet import NNModel_ThinMobileNet
                return NNModel_ThinMobileNet().create_model(args)
            case "mobilenet_v2":
                from .mobilenet._nn_model_mobilenet_v2 import NNModel_MobileNetV2
                return NNModel_MobileNetV2().create_model(args)
            case "mobilenet_v3":
                from .mobilenet._nn_model_mobilenet_v3 import NNModel_MobileNetV3
                return NNModel_MobileNetV3().create_model(args)
            case "resnet34":
                from .resnet._nn_model_resnet34 import NNModel_ResNet34
                return NNModel_ResNet34().create_model(args)
            case "vgg9":
                from .models._nn_model_vgg import NNModel_VGG9
                return NNModel_VGG9().create_model(args)
            case "vgg16":
                from .models._nn_model_vgg import NNModel_VGG16
                return NNModel_VGG16().create_model(args)

        raise ValueError(f"Unknown mode type '{args.model_type}'")
