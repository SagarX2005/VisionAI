"""Find labelled images in a folder.

Supported layouts:
    root/<class>/*.png                  (no splits)
    root/{train,val,test}/<class>/*.png (pre-split)
"""

from __future__ import annotations

from pathlib import Path

from visionflow.schemas import ImageRecord

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def load_dataset(root: str | Path) -> list[ImageRecord]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    subdirs = [d for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    if not subdirs:
        raise ValueError("Dataset folder has no class sub-folders.")

    records: list[ImageRecord] = []
    split_dirs = [d for d in subdirs if d.name.lower() in SPLIT_NAMES]
    if split_dirs and len(split_dirs) == len(subdirs):
        for sdir in split_dirs:
            split = SPLIT_NAMES[sdir.name.lower()]
            for cdir in sorted(d for d in sdir.iterdir() if d.is_dir()):
                records += [ImageRecord(path=str(p), label=cdir.name, split=split) for p in _images_in(cdir)]
    else:
        for cdir in subdirs:
            records += [ImageRecord(path=str(p), label=cdir.name) for p in _images_in(cdir)]

    if not records:
        raise ValueError("No images found. Expected root/<class>/<image> layout.")
    return records
