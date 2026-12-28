"""Categories shared by federated, split and one-shot communication records."""
from enum import Enum


class EByteDirection(str, Enum):

    up = "up"
    down = "down"

    __str__ = str.__str__
    __format__ = str.__format__


class EByteKind(str, Enum):

    sample = "sample"            # training sample payload (features, image or activation)
    activation = "activation"    # cut representation including any auxiliary tensors
    val = "val"                  # validation sample payload
    label = "label"
    grad = "grad"                # cut gradient
    sync = "sync"                # model or front weights
    meta = "meta"                # quantization side information
    calib = "calib"              # full activations sent for channel re-scoring
    mask = "mask"                # channel-selection message

    __str__ = str.__str__
    __format__ = str.__format__
