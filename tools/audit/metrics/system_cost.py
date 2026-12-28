"""Report only measured phases available in the run protocol."""
from __future__ import annotations

import math

from ..schema import Run


def measurements(run: Run) -> dict:
    timing = run.protocol.get("timings", {})
    if not timing:
        return {}
    if not isinstance(timing, dict):
        raise ValueError("Invalid timing record")
    epochs = timing.get("epochs", [])
    if [item["epoch"] for item in epochs] != list(range(1, len(run.records) + 1)):
        raise ValueError("Timing epochs differ from training records")

    def seconds(value):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError("Expected finite nonnegative phase timings")
        return float(value)

    # Preparation includes encoding and reception. Do not add those again.
    result = {k: seconds(timing[k]) for k in ("preparation_seconds", "encode_seconds", "receive_seconds")
              if k in timing}
    for key in ("train_seconds", "evaluation_seconds"):
        if all(key in item for item in epochs):
            result[key] = sum(seconds(item[key]) for item in epochs)
    return result
