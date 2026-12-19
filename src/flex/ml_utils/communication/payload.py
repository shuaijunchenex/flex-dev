"""Logical tensor sizes and explicit fixed-width transmission estimates."""
from collections.abc import Mapping


def tensor_bytes(value) -> int:
    """Count every transmitted tensor, including buffers, masks and repeated values."""
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return int(value.numel() * value.element_size())
    if isinstance(value, Mapping):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def state_bytes(state: Mapping, keys=None, *, bytes_per_value=None) -> int:
    """Size a state dict using its tensor dtypes or an explicit uniform wire width.

    The caller decides which keys are synchronized. A width models transmission
    cost only and never casts tensors or changes optimization precision.
    """
    keys = state.keys() if keys is None else keys
    if bytes_per_value is None or bytes_per_value == "actual":
        return sum(tensor_bytes(state[key]) for key in keys)
    if isinstance(bytes_per_value, str) and bytes_per_value.isdecimal():
        bytes_per_value = int(bytes_per_value)
    if type(bytes_per_value) is not int or bytes_per_value < 1:
        raise ValueError("bytes_per_value must be a positive integer or 'actual'")
    return sum(state[key].numel() for key in keys) * bytes_per_value
