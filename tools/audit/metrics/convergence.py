"""Within-run summaries. Cross-seed selections are performed independently."""
from __future__ import annotations

from ..schema import Run


def summarize(run: Run) -> dict:
    best = min(run.points, key=lambda p: (-p.val_accuracy, p.kib_per_sample, p.epoch))
    last = run.points[-1]
    return dict(selected_epoch=best.epoch, val_accuracy=best.val_accuracy, test_accuracy=best.test_accuracy,
                val_nll=best.val_nll, test_nll=best.test_nll, worst_domain_accuracy=best.worst_domain_accuracy,
                kib_per_sample=best.kib_per_sample, last_epoch=last.epoch, last_val_accuracy=last.val_accuracy,
                last_test_accuracy=last.test_accuracy, last_kib_per_sample=last.kib_per_sample)
