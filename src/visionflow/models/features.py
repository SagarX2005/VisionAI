"""Image feature extractors.

SELF-CONTAINED ON PURPOSE: this file is copied verbatim into every generated inspection app,
so it must only import numpy and Pillow (torch is imported lazily and only by ResNetEmbedding).
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def _load_gray(path: str, size: int) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((size, size)), dtype=np.float32)


class PixelFeatures:
    """Grayscale thumbnail + intensity histogram. Cheap baseline."""

    name = "pixels32"

    def __init__(self, size: int = 32) -> None:
        self.size = size

    def __call__(self, paths: list[str]) -> np.ndarray:
        rows = []
        for p in paths:
            g = _load_gray(p, self.size)
            hist = np.histogram(g, bins=16, range=(0, 255))[0].astype(np.float32)
            rows.append(np.concatenate([(g / 255.0).ravel(), hist / hist.sum()]))
        return np.vstack(rows)


class TextureFeatures:
    """HOG-lite: gradient-orientation histograms per cell + intensity histogram + global stats.

    Orientation/texture cues are what most surface defects (scratches, cracks, crazing) change.
    """

    name = "texture"

    def __init__(self, size: int = 64, cell: int = 16, bins: int = 9) -> None:
        self.size, self.cell, self.bins = size, cell, bins

    def _one(self, path: str) -> np.ndarray:
        g = _load_gray(path, self.size)
        gy, gx = np.gradient(g)
        mag = np.hypot(gx, gy)
        ang = np.arctan2(gy, gx) % np.pi
        idx = np.minimum((ang / np.pi * self.bins).astype(int), self.bins - 1)
        feats = []
        for i in range(0, self.size, self.cell):
            for j in range(0, self.size, self.cell):
                h = np.bincount(
                    idx[i : i + self.cell, j : j + self.cell].ravel(),
                    weights=mag[i : i + self.cell, j : j + self.cell].ravel(),
                    minlength=self.bins,
                )
                feats.append(h / (np.linalg.norm(h) + 1e-6))
        hist = np.histogram(g, bins=16, range=(0, 255))[0] / g.size
        lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
        stats = [g.mean() / 255, g.std() / 255, float(np.log1p(lap.var()))]
        return np.concatenate([*feats, hist, stats]).astype(np.float32)

    def __call__(self, paths: list[str]) -> np.ndarray:
        return np.vstack([self._one(p) for p in paths])


class ResNetEmbedding:
    """OPTIONAL: ImageNet ResNet-18 embeddings (needs torch + torchvision, downloads weights).

    Not exercised by the automated tests in the build environment (no torch available there).
    """

    name = "resnet18"

    def __init__(self, batch_size: int = 32, size: int = 224) -> None:
        self.batch_size, self.size = batch_size, size
        self._model = None

    def _ensure(self):
        if self._model is None:
            import torch
            import torchvision

            m = torchvision.models.resnet18(weights="DEFAULT")
            m.fc = torch.nn.Identity()
            self._model = m.eval()
        return self._model

    def __call__(self, paths: list[str]) -> np.ndarray:
        import torch

        model = self._ensure()
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        out = []
        for s in range(0, len(paths), self.batch_size):
            batch = []
            for p in paths[s : s + self.batch_size]:
                with Image.open(p) as im:
                    a = np.asarray(im.convert("RGB").resize((self.size, self.size)), dtype=np.float32) / 255.0
                batch.append(((a - mean) / std).transpose(2, 0, 1))
            with torch.no_grad():
                out.append(model(torch.from_numpy(np.stack(batch))).numpy())
        return np.vstack(out)


EXTRACTORS = {"pixels32": PixelFeatures, "texture": TextureFeatures, "resnet18": ResNetEmbedding}


def get_extractor(name: str):
    return EXTRACTORS[name]()
