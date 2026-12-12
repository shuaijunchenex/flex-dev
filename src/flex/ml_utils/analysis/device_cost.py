from __future__ import annotations

import torch
from torch import nn


class DeviceCost:
    """
    " Device-side compute of the upload schemes, in multiply-accumulates (MACs) per training sample, and the
    " device memory of a forward pass or a training step.

    Forward MACs count convolutions and linear layers of the device's part of the network on one
    input; training costs about 3x forward (forward, input gradients, weight gradients) and a frozen
    backbone with LoRA factors about 2x (no weight gradients of the frozen weights). Per scheme:
    frozen features run the front once per uploaded view; raw images run no network; a trainable front
    trains its front every epoch (2x with LoRA factors on a frozen front, SplitLoRA); federated learning
    trains the whole model every round.
    """

    TRAIN_FACTOR = 3
    LORA_TRAIN_FACTOR = 2

    @staticmethod
    def forward_macs(layers: nn.Module, input_size: int, channels: int = 3) -> int:
        total = 0

        def count(module, inputs, output):
            nonlocal total
            if isinstance(module, nn.Conv2d):
                total += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
            elif isinstance(module, nn.Linear):
                total += output.numel() * module.in_features

        hooks = [m.register_forward_hook(count) for m in layers.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        try:
            with torch.no_grad():
                layers.eval()(torch.zeros(1, channels, input_size, input_size))
        finally:
            for hook in hooks:
                hook.remove()
        return total

    @staticmethod
    def saved_activation_bytes(model: nn.Module, input_size: int, *, amp: bool = False, channels: int = 3,
                               batches: tuple[int, int] = (2, 4)) -> dict:
        """
        " Bytes autograd keeps from one forward pass for the backward pass, in the model's current modes.

        Saved tensors are counted once per storage, parameters excluded (they are weights). Two batch sizes
        separate ``per_sample`` (activations) from ``fixed`` (batch-independent, e.g. bf16 weight copies
        under ``amp``, which autocasts to bf16 as the trainers do).
        """
        params = {p.untyped_storage().data_ptr() for p in model.parameters()}

        def saved(batch: int) -> int:
            storages = {}

            def pack(t):
                storage = t.untyped_storage()
                if storage.data_ptr() not in params:
                    storages[storage.data_ptr()] = storage.nbytes()
                return t

            x = torch.zeros(batch, channels, input_size, input_size)
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), \
                    torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
                out = model(x)
            total = sum(storages.values())
            del out
            return total

        (b1, b2), (s1, s2) = batches, (saved(batches[0]), saved(batches[1]))
        per_sample = (s2 - s1) // (b2 - b1)
        return dict(per_sample=per_sample, fixed=s1 - b1 * per_sample)

    @classmethod
    def training_memory(cls, model: nn.Module, input_size: int, batch: int, *, amp: bool = False,
                        extra_per_sample: int = 0) -> dict:
        """
        " Device memory of one training step of ``model`` (in its current modes) with AdamW, in bytes.

        ``weights``: every parameter and buffer; ``gradients`` and ``optimizer`` (two AdamW moments): the
        trainable parameters; ``activations``: what autograd saves for ``batch`` samples plus
        ``extra_per_sample`` (e.g. the cut gradient a split front receives). Transient buffers of the
        backward pass are not counted, so ``total`` is the memory held across the step, a lower bound.
        """
        weights = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()))
        trainable = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        saved = cls.saved_activation_bytes(model, input_size, amp=amp)
        activations = saved["fixed"] + batch * (saved["per_sample"] + extra_per_sample)
        out = dict(weights=weights, gradients=trainable, optimizer=2 * trainable, activations=activations,
                   activations_per_sample=saved["per_sample"] + extra_per_sample)
        out["total"] = weights + 3 * trainable + activations
        return out

    @staticmethod
    def inference_peak_bytes(layers: nn.Sequential, input_size: int, *, channels: int = 3, dtype=torch.float32) -> int:
        """
        " Approximate peak activation memory of a forward pass without gradients on one sample: per top-level
        " layer, its input (kept for residual connections) plus the largest input + output of its leaves
        """
        peak, block_input, leaf_peak = 0, 0, 0
        size = torch.tensor([], dtype=dtype).element_size()

        def leaf(module, inputs, output):
            nonlocal leaf_peak
            leaf_peak = max(leaf_peak, (inputs[0].numel() + output.numel()) * size)

        hooks = [m.register_forward_hook(leaf) for m in layers.modules() if not list(m.children())]
        try:
            x = torch.zeros(1, channels, input_size, input_size)
            with torch.no_grad():
                for layer in layers.eval():
                    block_input, leaf_peak = x.numel() * size, 0
                    x = layer(x)
                    peak = max(peak, block_input + leaf_peak)
        finally:
            for hook in hooks:
                hook.remove()
        return peak

    @classmethod
    def per_sample(cls, scheme: str, epochs: int, *, front_macs: int = 0, full_macs: int = 0, views: int = 1,
                   lora: bool = False) -> int:
        """
        " Cumulative device MACs per training sample after ``epochs`` epochs (rounds) of ``scheme``:
        " ``frozen_once``, ``raw_once``, ``trainable_per_round`` or ``model_per_round``
        """
        match scheme:
            case "frozen_once":
                return front_macs * max(1, views)
            case "raw_once":
                return 0
            case "trainable_per_round":
                return (cls.LORA_TRAIN_FACTOR if lora else cls.TRAIN_FACTOR) * front_macs * epochs
            case "model_per_round":
                return (cls.LORA_TRAIN_FACTOR if lora else cls.TRAIN_FACTOR) * full_macs * epochs
        raise ValueError(f"Unknown upload scheme {scheme}")
