"""Optional memory and timing measurements for one split client visit."""
from contextlib import ExitStack, contextmanager
from functools import partial
from time import perf_counter

import torch

from flex.ml_utils.communication import tensor_bytes


class SplitProfiler:
    """Write phase totals and tensor peaks into the runner's existing visit record."""

    def __init__(self, row: dict, *, enabled: bool):
        self.row = row
        self.enabled = enabled

    def _peak(self, key, size):
        self.row[key] = max(self.row.get(key, 0), size)

    def _sample_optimizer(self, side, params, optimizer, *hook_args):
        grad_bytes = sum(tensor_bytes(p.grad) for p in params if p.grad is not None)
        slot_bytes = 0
        if optimizer is not None:
            slot_bytes = sum(tensor_bytes(v) for slot in optimizer.state.values()
                             for v in slot.values() if torch.is_tensor(v))
        self._peak(f"{side}_peak_grad_bytes", grad_bytes)
        self._peak(f"{side}_peak_optimizer_bytes", slot_bytes)

    @contextmanager
    def models(self, front, rear):
        if not self.enabled:
            yield
            return
        # Capture gradients before the trainer clears them, and remove hooks even on errors.
        with ExitStack() as hooks:
            for side, var in (("front", front), ("rear", rear)):
                params = list(var.model.parameters())
                self.row[side + "_parameter_bytes"] = sum(map(tensor_bytes, params))
                sample = partial(self._sample_optimizer, side, params)
                sample(var.optimizer)
                if var.optimizer is not None:
                    hooks.enter_context(var.optimizer.register_step_post_hook(sample))
            yield

    @contextmanager
    def step(self, phase, device):
        if not self.enabled:
            yield
            return
        device = torch.device(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            initial = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        yield
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            self._peak(phase + "_process_peak_bytes", peak)
            self._peak(phase + "_peak_delta_bytes", peak - initial)
        key = phase + "_seconds"
        self.row[key] = self.row.get(key, 0.0) + perf_counter() - start
