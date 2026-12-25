"""Model bake-off: several feature/classifier candidates, chosen on validation, scored once on test.

Design rules:
  * Duplicate groups never straddle splits (prevents leakage that inflates scores).
  * The test split is only used for the final winner - never for choosing between candidates.
  * Everything reported is measured; nothing is estimated or hardcoded.
"""

from __future__ import annotations

import hashlib
import platform
import re
import statistics
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from visionflow.models.features import get_extractor
from visionflow.schemas import (
    BakeoffResult,
    CandidateResult,
    ClassMetrics,
    EvalMetrics,
    ImageRecord,
    LatencyStats,
    SplitInfo,
)

OK_NAMES = {"ok", "good", "pass", "passed", "normal", "no_defect", "nodefect", "non_defective", "defect_free"}
SPLITS = ("train", "val", "test")


def norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_ok_class(classes: list[str]) -> str | None:
    for c in classes:
        if norm_name(c) in OK_NAMES:
            return c
    return None


# ------------------------------------------------------------------ splitting


class _UF:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.p[self.find(a)] = self.find(b)


def _group_ids(records: list[ImageRecord], dup_groups: list[list[str]]) -> list[str]:
    uf = _UF()
    for members in dup_groups:
        for m in members[1:]:
            uf.union(members[0], m)
    return [uf.find(r.path) for r in records]


def _assign(
    indices: list[int],
    groups: list[str],
    labels: list[str],
    names: tuple[str, ...],
    fractions: tuple[float, ...],
    rng: np.random.Generator,
) -> dict[str, list[int]]:
    """Assign whole duplicate-groups to splits, stratified by class."""
    out: dict[str, list[int]] = {n: [] for n in names}
    by_class: dict[str, dict[str, list[int]]] = {}
    for i in indices:
        by_class.setdefault(labels[i], {}).setdefault(groups[i], []).append(i)

    for cls, gmap in sorted(by_class.items()):
        glist = sorted(gmap)
        rng.shuffle(glist)
        needed = sum(1 for f in fractions if f > 0)
        if len(glist) < needed:
            raise ValueError(
                f"Class '{cls}' has only {len(glist)} independent image group(s) after merging "
                f"duplicates; need at least {needed} to build train/val/test splits."
            )
        total = sum(len(gmap[g]) for g in glist)
        target = {n: f * total for n, f in zip(names, fractions, strict=True)}
        got = dict.fromkeys(names, 0)
        # guarantee every non-train split gets at least one group
        order = [n for n in names if n != names[0] and target[n] > 0]
        for n, g in zip(order, glist, strict=False):
            out[n] += gmap[g]
            got[n] += len(gmap[g])
        for g in glist[len(order) :]:
            n = max(names, key=lambda s: target[s] - got[s])
            out[n] += gmap[g]
            got[n] += len(gmap[g])
    return out


def make_splits(
    records: list[ImageRecord], dup_groups: list[list[str]], seed: int = 0
) -> tuple[dict[str, list[int]], SplitInfo]:
    rng = np.random.default_rng(seed)
    labels = [r.label for r in records]
    groups = _group_ids(records, dup_groups)
    provided = {r.split for r in records if r.split}

    if provided >= {"train", "test"}:
        splits = {s: [i for i, r in enumerate(records) if r.split == s] for s in SPLITS}
        method = "provided"
        if not splits["val"]:
            sub = _assign(splits["train"], groups, labels, ("train", "val"), (0.85, 0.15), rng)
            splits["train"], splits["val"] = sub["train"], sub["val"]
            method = "provided (val carved from train)"
    else:
        splits = _assign(list(range(len(records))), groups, labels, SPLITS, (0.70, 0.15, 0.15), rng)
        method = "group_stratified"

    test_classes = {labels[i] for i in splits["test"]}
    missing = sorted(set(labels) - test_classes)
    info = SplitInfo(
        method=method,
        seed=seed,
        counts={s: len(v) for s, v in splits.items()},
        classes_missing_in_test=missing,
    )
    return splits, info


# ------------------------------------------------------------------ evaluation


def evaluate(
    y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None, classes: list[str], ok_class: str | None
) -> EvalMetrics:
    k = len(classes)
    labels = list(range(k))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        classes[i]: ClassMetrics(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i]))
        for i in labels
    }
    auc = None
    if proba is not None and len(set(y_true.tolist())) == k:
        try:
            auc = float(
                roc_auc_score(
                    y_true, proba[:, 1] if k == 2 else proba, multi_class="ovr", average="macro", labels=labels
                )
                if k > 2
                else roc_auc_score(y_true, proba[:, 1])
            )
        except ValueError:
            auc = None

    frr = far = None
    n_ok = n_def = 0
    if ok_class is not None:
        ok_idx = classes.index(ok_class)
        is_ok = y_true == ok_idx
        n_ok, n_def = int(is_ok.sum()), int((~is_ok).sum())
        if n_ok:
            frr = float(np.mean(y_pred[is_ok] != ok_idx))
        if n_def:
            far = float(np.mean(y_pred[~is_ok] == ok_idx))

    return EvalMetrics(
        n=int(len(y_true)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        macro_roc_auc=auc,
        per_class=per_class,
        classes=classes,
        confusion_matrix=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        ok_class=ok_class,
        false_reject_rate=frr,
        false_accept_rate=far,
        n_ok=n_ok,
        n_defective=n_def,
    )


# ------------------------------------------------------------------ candidates


def default_candidates(seed: int, use_cnn: bool = False) -> list[tuple[str, str, str, object]]:
    """(name, extractor, classifier-name, classifier-factory)."""
    cands = [
        ("pixels32+logreg", "pixels32", "LogisticRegression", lambda: LogisticRegression(max_iter=3000)),
        ("texture+logreg", "texture", "LogisticRegression", lambda: LogisticRegression(max_iter=3000)),
        (
            "texture+random_forest",
            "texture",
            "RandomForest",
            lambda: RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1),
        ),
    ]
    if use_cnn:
        cands.append(("resnet18+logreg", "resnet18", "LogisticRegression", lambda: LogisticRegression(max_iter=3000)))
    return cands


def _fingerprint(root: Path, records: list[ImageRecord]) -> str:
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: r.path):
        p = Path(r.path)
        h.update(f"{p.relative_to(root) if root in p.parents else p.name}|{p.stat().st_size}|{r.label}\n".encode())
    return h.hexdigest()


def run_bakeoff(
    records: list[ImageRecord],
    dup_groups: list[list[str]],
    dataset_root: str | Path,
    out_dir: str | Path,
    seed: int = 0,
    use_cnn: bool = False,
    ok_class: str | None = None,
) -> BakeoffResult:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = sorted({r.label for r in records})
    ok_class = ok_class if ok_class in classes else find_ok_class(classes)
    class_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([class_idx[r.label] for r in records])
    paths = [r.path for r in records]

    splits, split_info = make_splits(records, dup_groups, seed)
    tr, va, te = (np.array(splits[s]) for s in SPLITS)
    notes: list[str] = []
    if split_info.classes_missing_in_test:
        notes.append(f"No test images for: {', '.join(split_info.classes_missing_in_test)}")

    feature_cache: dict[str, np.ndarray | None] = {}
    candidates: list[CandidateResult] = []
    fitted: dict[str, object] = {}

    for name, ext_name, clf_name, factory in default_candidates(seed, use_cnn):
        t0 = time.perf_counter()
        try:
            if ext_name not in feature_cache:
                feature_cache[ext_name] = get_extractor(ext_name)(paths)
            x = feature_cache[ext_name]
            pipe = make_pipeline(StandardScaler(), factory())
            pipe.fit(x[tr], y[tr])
            pred = pipe.predict(x[va])
            candidates.append(
                CandidateResult(
                    name=name,
                    feature_extractor=ext_name,
                    classifier=clf_name,
                    val_macro_f1=float(f1_score(y[va], pred, average="macro", zero_division=0)),
                    val_accuracy=float(accuracy_score(y[va], pred)),
                    train_seconds=round(time.perf_counter() - t0, 3),
                )
            )
            fitted[name] = pipe
        except Exception as exc:  # noqa: BLE001 - a failing candidate must not stop the bake-off
            candidates.append(
                CandidateResult(
                    name=name,
                    feature_extractor=ext_name,
                    classifier=clf_name,
                    val_macro_f1=0.0,
                    val_accuracy=0.0,
                    train_seconds=round(time.perf_counter() - t0, 3),
                    error=f"{type(exc).__name__}: {exc}"[:200],
                )
            )

    ok_cands = [c for c in candidates if c.error is None]
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
    }
    fingerprint = _fingerprint(Path(dataset_root), records)
    if not ok_cands:
        return BakeoffResult(
            winner=None,
            candidates=candidates,
            split=split_info,
            dataset_fingerprint=fingerprint,
            library_versions=versions,
            notes=[*notes, "Every candidate failed; nothing was trained."],
        )

    best = max(ok_cands, key=lambda c: (c.val_macro_f1, c.val_accuracy, -c.train_seconds))
    pipe = fitted[best.name]
    x = feature_cache[best.feature_extractor]
    proba = pipe.predict_proba(x[te]) if hasattr(pipe, "predict_proba") else None
    test_metrics = evaluate(y[te], pipe.predict(x[te]), proba, classes, ok_class)

    # latency: real end-to-end per image (load + features + predict) on THIS machine
    extractor = get_extractor(best.feature_extractor)
    times = []
    for i in te[: min(len(te), 50)]:
        t0 = time.perf_counter()
        pipe.predict_proba(extractor([paths[i]]))
        times.append((time.perf_counter() - t0) * 1000)
    latency = LatencyStats(
        p50_ms=round(statistics.median(times), 2),
        p95_ms=round(float(np.percentile(times, 95)), 2),
        n=len(times),
        measured_on=f"{platform.system()} {platform.machine()}, python {versions['python']}",
    )

    joblib.dump(
        {
            "pipeline": pipe,
            "classes": classes,
            "extractor": best.feature_extractor,
            "ok_class": ok_class,
            "seed": seed,
            "sklearn_version": sklearn.__version__,
        },
        out_dir / "model.joblib",
    )
    return BakeoffResult(
        winner=best.name,
        candidates=candidates,
        split=split_info,
        test_metrics=test_metrics,
        latency=latency,
        dataset_fingerprint=fingerprint,
        library_versions=versions,
        notes=notes,
    )
