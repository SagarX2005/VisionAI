import json
import zipfile
from pathlib import Path

from helpers import NAMES

from visionflow.pipeline import run_pipeline
from visionflow.spec import parse_with_rules
from visionflow.synthetic import make_synthetic_dataset

SPEC = "I manufacture metal bearings. Detect scratches and rust. Need 90% accuracy, false rejection below 5%."


def test_end_to_end_delivers_a_working_app(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=120, class_names=NAMES)
    m = run_pipeline(root, parse_with_rules(SPEC), tmp_path / "run", accept_warnings=True)
    assert m.status == "delivered_for_review", m.error
    assert [s.name for s in m.steps] == ["data_lab", "bakeoff", "acceptance", "generate_app", "app_self_test"]
    assert m.app_tests["ran"] and m.app_tests["passed"]  # the app's own tests really ran and passed
    assert m.acceptance_overall in {"accepted", "incomplete"}

    app = Path(m.app_dir)
    for rel in (
        "app/api.py",
        "app/predict.py",
        "app/features.py",
        "model/model.joblib",
        "model/model_card.json",
        "reports/acceptance_report.md",
        "reports/dataset_report.md",
        "requirements.txt",
        "Dockerfile",
        "README.md",
        "tests/test_smoke.py",
    ):
        assert (app / rel).exists(), rel
    assert list((app / "samples").glob("*.png"))
    assert not any("visionflow" in p.read_text() for p in (app / "app").glob("*.py"))  # standalone
    with zipfile.ZipFile(m.app_zip) as zf:
        assert any(n.endswith("model/model.joblib") for n in zf.namelist())
    assert json.loads((app / "model" / "model_card.json").read_text())["limitations"]
    assert json.loads((tmp_path / "run" / "manifest.json").read_text())["status"] == "delivered_for_review"


def test_blocked_by_data_leakage_and_nothing_is_trained(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=60, split=True, inject_leakage=2, class_names=NAMES)
    m = run_pipeline(root, parse_with_rules(SPEC), tmp_path / "run", accept_warnings=True)
    assert m.status == "blocked" and any("leakage" in r for r in m.blocked_reason)
    assert m.app_dir is None and not (tmp_path / "run" / "model").exists()


def test_warnings_need_explicit_acknowledgement(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=60, class_names=NAMES)  # <100/class -> warning
    m = run_pipeline(root, parse_with_rules(SPEC), tmp_path / "run")
    assert m.status == "blocked" and m.dataset_verdict == "ready_with_warnings"
    m2 = run_pipeline(root, parse_with_rules(SPEC), tmp_path / "run2", accept_warnings=True)
    assert m2.status == "delivered_for_review"


def test_failed_acceptance_is_reported_not_hidden(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=100, class_names=NAMES, contrast=0.05, noise=30)
    m = run_pipeline(root, parse_with_rules(SPEC), tmp_path / "run", accept_warnings=True)
    assert m.status == "delivered_for_review" and m.acceptance_overall == "failed"
    md = (Path(m.app_dir) / "reports" / "acceptance_report.md").read_text()
    assert "Overall: FAILED" in md and "FAIL" in md
    assert "FAILED" in (Path(m.app_dir) / "README.md").read_text()


def test_missing_dataset_is_recorded_as_failure(tmp_path):
    m = run_pipeline(tmp_path / "nope", parse_with_rules(SPEC), tmp_path / "run")
    assert m.status == "failed" and "not found" in m.error
