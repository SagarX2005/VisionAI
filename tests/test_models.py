import joblib
import numpy as np
from helpers import NAMES, bakeoff_for

from visionflow.datalab.duplicates import find_duplicates
from visionflow.datalab.loader import load_dataset
from visionflow.models.bakeoff import find_ok_class, make_splits
from visionflow.models.features import PixelFeatures, TextureFeatures
from visionflow.synthetic import make_synthetic_dataset


def test_find_ok_class():
    assert find_ok_class(["Scratch", "OK", "rust"]) == "OK"
    assert find_ok_class(["good", "bad"]) == "good"
    assert find_ok_class(["a", "b"]) is None


def test_features_shapes_and_determinism(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=3)
    paths = [str(p) for p in sorted(root.rglob("*.png"))][:4]
    for ext in (PixelFeatures(), TextureFeatures()):
        a, b = ext(paths), ext(paths)
        assert a.shape[0] == 4 and np.array_equal(a, b) and np.isfinite(a).all()


def test_splits_keep_duplicates_together_and_cover_all_classes(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=60, inject_duplicates=5)
    recs = load_dataset(root)
    exact, near, _, _ = find_duplicates(recs)
    groups = [g.members for g in exact + near]
    splits, info = make_splits(recs, groups, seed=1)
    where = {recs[i].path: s for s, idx in splits.items() for i in idx}
    for g in groups:
        assert len({where[p] for p in g}) == 1  # a duplicate group never straddles splits
    assert sum(info.counts.values()) == len(recs)
    assert info.classes_missing_in_test == []
    assert set(splits["train"]).isdisjoint(splits["test"]) and set(splits["val"]).isdisjoint(splits["test"])


def test_splits_deterministic_for_seed(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=40)
    recs = load_dataset(root)
    assert make_splits(recs, [], 3)[0] == make_splits(recs, [], 3)[0]
    assert make_splits(recs, [], 3)[0] != make_splits(recs, [], 4)[0]


def test_bakeoff_trains_and_saves_loadable_model(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=80, class_names=NAMES)
    _, res = bakeoff_for(root, tmp_path / "out")
    assert res.winner and all(c.error is None for c in res.candidates)
    assert len(res.candidates) == 3
    m = res.test_metrics
    assert m.ok_class == "ok" and m.n > 0 and m.accuracy > 0.9
    assert res.latency.p95_ms >= res.latency.p50_ms > 0
    bundle = joblib.load(tmp_path / "out" / "model.joblib")
    assert bundle["classes"] == sorted(NAMES) and bundle["ok_class"] == "ok"
    assert len(res.dataset_fingerprint) == 64


def test_bakeoff_reproducible(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=60, class_names=NAMES)
    _, a = bakeoff_for(root, tmp_path / "o1", seed=2)
    _, b = bakeoff_for(root, tmp_path / "o2", seed=2)
    assert a.winner == b.winner
    assert a.test_metrics.confusion_matrix == b.test_metrics.confusion_matrix
    assert a.dataset_fingerprint == b.dataset_fingerprint


def test_hard_data_gives_honest_low_scores(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=100, class_names=NAMES, contrast=0.05, noise=30)
    _, res = bakeoff_for(root, tmp_path / "out")
    assert res.test_metrics.accuracy < 0.9  # no inflated results on genuinely hard data
