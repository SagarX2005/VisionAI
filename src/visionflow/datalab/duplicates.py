"""Exact/near-duplicate detection, split leakage, and label conflicts."""

from __future__ import annotations

import hashlib
from collections import defaultdict

import imagehash
import numpy as np
from PIL import Image

from visionflow.schemas import DuplicateGroup, ImageRecord

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _phash(path: str) -> int:
    with Image.open(path) as im:
        return int(str(imagehash.phash(im.convert("L"))), 16)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def _near_pairs(hashes: np.ndarray, max_distance: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    n = len(hashes)
    chunk = 256
    for start in range(0, n, chunk):
        block = hashes[start : start + chunk]
        xor = block[:, None] ^ hashes[None, :]
        dist = _POPCOUNT[xor.view(np.uint8)].reshape(*xor.shape, 8).sum(axis=2)
        rows, cols = np.nonzero(dist <= max_distance)
        for r, c in zip(rows, cols, strict=True):
            i, j = start + int(r), int(c)
            if i < j:
                pairs.append((i, j))
    return pairs


def _group(kind: str, members: list[ImageRecord]) -> DuplicateGroup:
    return DuplicateGroup(
        kind=kind,
        members=[m.path for m in members],
        labels=[m.label for m in members],
        splits=[m.split for m in members],
    )


def find_duplicates(
    records: list[ImageRecord], near_distance: int = 3
) -> tuple[list[DuplicateGroup], list[DuplicateGroup], list[DuplicateGroup], list[DuplicateGroup]]:
    """Return (exact, near, leakage, label_conflicts).

    near_distance is the max perceptual-hash Hamming distance (0-64). Textured
    industrial surfaces can look alike, so keep it low and review the groups.
    """
    exact_buckets: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        exact_buckets[_sha256(rec.path)].append(rec)
    exact = [_group("exact", m) for m in exact_buckets.values() if len(m) > 1]
    exact_paths = {p for g in exact for p in g.members}

    hashes = np.array([_phash(r.path) for r in records], dtype=np.uint64)
    uf = _UnionFind(len(records))
    for i, j in _near_pairs(hashes, near_distance):
        uf.union(i, j)
    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(records)):
        clusters[uf.find(idx)].append(idx)

    near: list[DuplicateGroup] = []
    all_dupe_groups: list[DuplicateGroup] = list(exact)
    for idxs in clusters.values():
        if len(idxs) < 2:
            continue
        members = [records[i] for i in idxs]
        group = _group("near", members)
        all_dupe_groups.append(group)
        if not all(m.path in exact_paths for m in members):
            near.append(group)

    leakage = [g for g in all_dupe_groups if len({s for s in g.splits if s}) > 1]
    conflicts = [g for g in all_dupe_groups if len(set(g.labels)) > 1]
    return exact, near, leakage, conflicts
