"""Initialize a named convolution with reproducible LoRA factors."""
import hashlib
import math

import torch
from torch import nn

from ...ml_algorithms.lora import MSLoRAConv2d


@torch.no_grad()
def adapt_convolution(layer, name, rank, alpha, reference_rank, reference_scale, seed):
    kernel = layer.kernel_size[0]
    adapted = MSLoRAConv2d(
        layer.in_channels, layer.out_channels, kernel, r=rank, lora_alpha=alpha,
        stride=layer.stride, padding=layer.padding, dilation=layer.dilation,
        groups=layer.groups, padding_mode=layer.padding_mode,
        bias=layer.bias is not None, merge_weights=False,
    )
    adapted.weight.copy_(layer.weight)
    if layer.bias is not None:
        adapted.bias.copy_(layer.bias)
        adapted.bias.requires_grad_(False)

    # Generate the same maximum-width A for a named layer in both experimental arms.
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big"))
    reference_A = adapted.weight.new_empty(reference_rank * kernel, layer.in_channels * kernel)
    nn.init.kaiming_uniform_(reference_A, a=math.sqrt(5), generator=generator)
    # Express the reference initialization in this layer's alpha/r coordinates.
    adapted.lora_A.copy_(reference_A[:rank * kernel] * math.sqrt(reference_scale / adapted.scaling))
    return adapted
