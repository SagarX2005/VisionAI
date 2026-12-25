"""Class balance and sample-size checks."""

from __future__ import annotations

from collections import Counter

from visionflow.schemas import ClassBalance, ImageRecord

DEFAULT_MIN_PER_CLASS = 100  # rule of thumb for fine-tuning a pretrained CNN, not a guarantee


def class_balance(records: list[ImageRecord], min_per_class: int = DEFAULT_MIN_PER_CLASS) -> ClassBalance:
    counts = Counter(r.label for r in records)
    ratio = (max(counts.values()) / min(counts.values())) if counts else None
    below = {c: min_per_class - n for c, n in counts.items() if n < min_per_class}
    return ClassBalance(
        counts=dict(sorted(counts.items())),
        imbalance_ratio=round(ratio, 2) if ratio else None,
        below_recommended=dict(sorted(below.items())),
        min_per_class_used=min_per_class,
    )
