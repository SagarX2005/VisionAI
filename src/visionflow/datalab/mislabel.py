"""Mislabel suspect detection with cleanlab (confident learning).

Pipeline: features -> cross-validated class probabilities -> cleanlab label issues.
The feature extractor is pluggable. The default (downsampled pixels) needs no GPU;
Phase 1B swaps in CNN embeddings for stronger results on real industrial images.
"""

from __future__ import annotations

from collections import Counter
from typing import Protocol

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from visionflow.schemas import ImageRecord, LabelSuspect, MislabelResult


class FeatureExtractor(Protocol):
    name: str

    def __call__(self, paths: list[str]) -> np.ndarray: ...


class PixelFeatures:
    """Grayscale thumbnail + intensity histogram. Cheap and deterministic."""

    name = "pixels32+hist"

    def __init__(self, size: int = 32) -> None:
        self.size = size

    def __call__(self, paths: list[str]) -> np.ndarray:
        rows = []
        for p in paths:
            with Image.open(p) as im:
                g = im.convert("L")
                thumb = np.asarray(g.resize((self.size, self.size)), dtype=np.float32) / 255.0
                hist = np.histogram(np.asarray(g), bins=16, range=(0, 255))[0].astype(np.float32)
            rows.append(np.concatenate([thumb.ravel(), hist / max(hist.sum(), 1.0)]))
        x = np.vstack(rows)
        return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-6)


def find_label_suspects(
    records: list[ImageRecord],
    extractor: FeatureExtractor | None = None,
    max_suspects: int | None = None,
    seed: int = 0,
) -> MislabelResult:
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores

    extractor = extractor or PixelFeatures()
    counts = Counter(r.label for r in records)
    if len(counts) < 2:
        return MislabelResult(ran=False, note="Need at least 2 classes.", feature_extractor=extractor.name)
    if min(counts.values()) < 5:
        return MislabelResult(
            ran=False,
            note="Skipped: a class has fewer than 5 images, too few for reliable cross-validation.",
            feature_extractor=extractor.name,
        )

    classes = sorted(counts)
    y = np.array([classes.index(r.label) for r in records])
    x = extractor([r.path for r in records])

    n_splits = int(min(5, min(counts.values())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    probs = cross_val_predict(model, x, y, cv=cv, method="predict_proba")

    issue_idx = find_label_issues(labels=y, pred_probs=probs, return_indices_ranked_by="self_confidence")
    scores = get_label_quality_scores(labels=y, pred_probs=probs)

    limit = max_suspects if max_suspects is not None else max(10, int(0.05 * len(records)))
    suspects = [
        LabelSuspect(
            path=records[i].path,
            given_label=classes[y[i]],
            predicted_label=classes[int(probs[i].argmax())],
            quality_score=round(float(scores[i]), 4),
            rank=rank,
        )
        for rank, i in enumerate(issue_idx[:limit], start=1)
    ]
    return MislabelResult(
        ran=True,
        note=(
            f"{len(issue_idx)} candidate(s) flagged; showing {len(suspects)}. "
            "These need human review - they are not proven errors."
        ),
        feature_extractor=extractor.name,
        suspects=suspects,
    )
