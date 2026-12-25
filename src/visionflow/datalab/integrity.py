"""File integrity and basic image-quality checks."""

from __future__ import annotations

from collections import Counter

import numpy as np
from PIL import Image

from visionflow.schemas import ImageRecord, IntegrityIssue, QualityStats

MIN_SIDE = 32
DARK_MEAN = 15.0
BRIGHT_MEAN = 240.0
FLAT_STD = 2.0


def _sharpness(gray: np.ndarray) -> float:
    """Variance of a 4-neighbour Laplacian (higher = sharper)."""
    g = gray.astype(np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def check_integrity(
    records: list[ImageRecord],
) -> tuple[list[IntegrityIssue], QualityStats, set[str]]:
    """Return (issues, stats, set of corrupt paths)."""
    issues: list[IntegrityIssue] = []
    corrupt: set[str] = set()
    sizes: Counter[str] = Counter()
    sharp: list[float] = []
    bright: list[float] = []

    for rec in records:
        try:
            with Image.open(rec.path) as im:
                im.verify()
            with Image.open(rec.path) as im:
                gray = np.asarray(im.convert("L"))
                size = im.size
        except Exception as exc:  # noqa: BLE001 - any decode failure means unusable file
            corrupt.add(rec.path)
            issues.append(IntegrityIssue(path=rec.path, issue="corrupt", detail=str(exc)[:120]))
            continue

        sizes[f"{size[0]}x{size[1]}"] += 1
        mean, std = float(gray.mean()), float(gray.std())
        sharp.append(_sharpness(gray))
        bright.append(mean)

        if min(size) < MIN_SIDE:
            issues.append(IntegrityIssue(path=rec.path, issue="too_small", detail=f"{size}"))
        if std < FLAT_STD:
            issues.append(IntegrityIssue(path=rec.path, issue="flat_or_blank", detail=f"std={std:.2f}"))
        elif mean < DARK_MEAN:
            issues.append(IntegrityIssue(path=rec.path, issue="very_dark", detail=f"mean={mean:.1f}"))
        elif mean > BRIGHT_MEAN:
            issues.append(IntegrityIssue(path=rec.path, issue="very_bright", detail=f"mean={mean:.1f}"))

    stats = QualityStats(
        n_checked=len(records),
        n_corrupt=len(corrupt),
        n_issues=len(issues),
        distinct_sizes=len(sizes),
        most_common_size=sizes.most_common(1)[0][0] if sizes else None,
        median_sharpness=float(np.median(sharp)) if sharp else None,
        median_brightness=float(np.median(bright)) if bright else None,
    )
    return issues, stats, corrupt
