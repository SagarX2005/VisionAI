import numpy as np
import pytest
from PIL import Image

from visionflow.datalab import analyze_dataset, render_markdown
from visionflow.datalab.loader import load_dataset
from visionflow.synthetic import make_synthetic_dataset


def test_loader_flat_and_split_layouts(tmp_path):
    flat = make_synthetic_dataset(tmp_path / "flat", per_class=5)
    assert {r.label for r in load_dataset(flat)} == {"stripes", "blobs", "grid"}
    assert all(r.split is None for r in load_dataset(flat))
    split = make_synthetic_dataset(tmp_path / "split", per_class=20, split=True)
    assert {r.split for r in load_dataset(split)} == {"train", "val", "test"}


def test_loader_rejects_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        load_dataset(tmp_path / "empty")


def test_finds_injected_exact_duplicates(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=30, inject_duplicates=3)
    report = analyze_dataset(root)
    assert len(report.exact_duplicate_groups) == 3


def test_detects_split_leakage_and_blocks(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=30, split=True, inject_leakage=2)
    report = analyze_dataset(root)
    assert len(report.leakage_groups) >= 2
    assert report.readiness.verdict == "not_ready"
    assert any("leakage" in b for b in report.readiness.blockers)


def test_flags_swapped_labels_as_suspects(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=60, swap_labels=4)
    report = analyze_dataset(root)
    assert report.mislabel.ran
    flagged = {s.path.split("/")[-1] for s in report.mislabel.suspects}
    swapped = {f"swapped_{i}.png" for i in range(4)}
    assert len(flagged & swapped) >= 3  # recall on injected errors


def test_clean_dataset_has_no_blockers(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=120)
    report = analyze_dataset(root)
    assert report.readiness.blockers == []
    assert report.balance.below_recommended == {}


def test_corrupt_file_reported_and_excluded(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=30)
    bad = root / "grid" / "broken.png"
    bad.write_bytes(b"not an image")
    report = analyze_dataset(root)
    assert report.quality.n_corrupt == 1
    assert any(i.issue == "corrupt" for i in report.integrity_issues)
    assert report.n_images == 90


def test_blank_image_flagged(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=30)
    Image.fromarray(np.zeros((64, 64), dtype=np.uint8)).save(root / "blobs" / "black.png")
    report = analyze_dataset(root)
    assert any(i.issue == "flat_or_blank" for i in report.integrity_issues)


def test_tiny_class_is_blocker(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=30)
    for p in sorted((root / "grid").glob("*.png"))[5:]:
        p.unlink()
    report = analyze_dataset(root)
    assert report.readiness.verdict == "not_ready"
    assert any("grid" in b for b in report.readiness.blockers)


def test_markdown_render(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=30)
    md = render_markdown(analyze_dataset(root))
    assert md.startswith("# Dataset readiness report")
    assert "not a prediction of model accuracy" in md
