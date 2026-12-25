"""Generate a small synthetic defect dataset for demos and tests.

Each class has a distinct visual pattern. Knobs:
  * class_names - folder names for the 3 patterns (e.g. ("ok", "scratch", "rust"))
  * contrast / noise - make the classes harder to tell apart (to test failure paths)
  * inject_* - add duplicates, split leakage or swapped labels for the Data Lab to find
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

PATTERNS = ("stripes", "blobs", "grid")


def _make(pattern: str, rng: np.random.Generator, size: int = 64, contrast: float = 1.0, noise: float = 0.0):
    yy, xx = np.mgrid[0:size, 0:size]
    base = 110 + rng.normal(0, 6 + noise, (size, size))
    if pattern == "stripes":
        phase = rng.uniform(0, 6.28)
        base += 70 * contrast * np.sin(xx / 3.0 + phase)
    elif pattern == "blobs":
        for _ in range(4):
            cx, cy = rng.integers(8, size - 8, 2)
            base += 120 * contrast * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rng.uniform(4, 8) ** 2)))
    elif pattern == "grid":
        off = int(rng.integers(0, 8))
        base[((xx + off) % 8) < 2] += 90 * contrast
        base[((yy + off) % 8) < 2] += 90 * contrast
    return np.clip(base, 0, 255).astype(np.uint8)


def make_synthetic_dataset(
    out_dir: str | Path,
    per_class: int = 60,
    seed: int = 0,
    inject_duplicates: int = 0,
    inject_leakage: int = 0,
    swap_labels: int = 0,
    split: bool = False,
    class_names: tuple[str, str, str] | None = None,
    contrast: float = 1.0,
    noise: float = 0.0,
) -> Path:
    out = Path(out_dir)
    rng = np.random.default_rng(seed)
    names = dict(zip(PATTERNS, class_names or PATTERNS, strict=True))
    saved: dict[str, list[Path]] = {p: [] for p in PATTERNS}

    for pattern in PATTERNS:
        for i in range(per_class):
            if split:
                frac = i / per_class
                sp = "train" if frac < 0.7 else ("val" if frac < 0.85 else "test")
            else:
                sp = None
            folder = out / sp / names[pattern] if sp else out / names[pattern]
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{names[pattern]}_{i:03d}.png"
            Image.fromarray(_make(pattern, rng, contrast=contrast, noise=noise)).save(path)
            saved[pattern].append(path)

    first = saved[PATTERNS[0]]
    for k in range(inject_duplicates):
        src = first[k]
        Image.open(src).save(src.with_name(src.stem + "_copy.png"))
    if split:
        for k in range(inject_leakage):
            src = saved[PATTERNS[1]][k]  # a train image
            dst_dir = out / "test" / names[PATTERNS[1]]
            Image.open(src).save(dst_dir / f"leak_{k}.png")
    for k in range(swap_labels):
        src = saved[PATTERNS[2]][k]
        dst_dir = (src.parent.parent / names[PATTERNS[0]]) if split else (out / names[PATTERNS[0]])
        dst_dir.mkdir(parents=True, exist_ok=True)
        src.rename(dst_dir / f"swapped_{k}.png")
    return out
