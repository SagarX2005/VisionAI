from helpers import NAMES, bakeoff_for

from visionflow.acceptance import derive_criteria, evaluate_acceptance, render_acceptance_markdown
from visionflow.acceptance.criteria import match_defect_class
from visionflow.acceptance.engine import wilson_interval
from visionflow.schemas import CriterionStatus, RequirementSpec
from visionflow.spec import parse_with_rules
from visionflow.synthetic import make_synthetic_dataset

FULL = (
    "I manufacture metal bearings. Detect scratches, rust and cracks. 500 images. "
    "Need 90% accuracy, false rejection below 5%, under 500 ms. Generate inspection reports and a dashboard. "
    "Connect to a PLC."
)


def by_ref(report, prefix):
    return [c for c in report.criteria if c.requirement_ref.startswith(prefix)]


def test_defect_name_matching():
    assert match_defect_class("scratch", ["Scratches", "ok"]) == "Scratches"
    assert match_defect_class("missing_hole", ["missing-hole"]) == "missing-hole"
    assert match_defect_class("crack", ["scratch"]) is None


def test_no_criteria_invented_for_unstated_targets():
    spec = RequirementSpec(product="x", defect_classes=["scratch"])
    criteria, unspecified = derive_criteria(spec, ["ok", "scratch"])
    refs = {c.requirement_ref for c in criteria}
    assert refs == {"defect_classes:scratch"}  # only coverage; no recall/accuracy/latency invented
    assert {"accuracy_target", "max_false_reject_rate", "latency_ms"} <= set(unspecified)


def test_every_criterion_traces_to_a_requirement():
    criteria, _ = derive_criteria(parse_with_rules(FULL), ["ok", "rust", "scratch"])
    assert criteria and all(c.requirement_ref for c in criteria)
    assert len({c.id for c in criteria}) == len(criteria)


def test_pass_fail_unverified_on_good_data(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=100, class_names=NAMES)
    _, bake = bakeoff_for(root, tmp_path / "o")
    rep = evaluate_acceptance(parse_with_rules(FULL), bake, {"report": True})
    st = {c.requirement_ref: c.status for c in rep.criteria}
    assert st["accuracy_target"] == CriterionStatus.PASSED
    assert st["max_false_reject_rate"] == CriterionStatus.PASSED
    assert st["latency_ms"] == CriterionStatus.PASSED
    assert st["defect_classes:crack"] == CriterionStatus.UNVERIFIED  # no crack images exist
    assert st["defect_classes:crack+accuracy_target"] == CriterionStatus.UNVERIFIED
    assert st["deliverables:dashboard"] == CriterionStatus.UNVERIFIED
    assert st["integrations:plc"] == CriterionStatus.UNVERIFIED
    assert rep.overall == "incomplete"  # unverified items prevent "accepted"
    assert "crack" in " ".join(c.reason for c in by_ref(rep, "defect_classes:crack"))


def test_fails_on_hard_data(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=100, class_names=NAMES, contrast=0.05, noise=30)
    _, bake = bakeoff_for(root, tmp_path / "o")
    rep = evaluate_acceptance(parse_with_rules("Detect scratches. Need 90% accuracy."), bake)
    acc = by_ref(rep, "accuracy_target")[0]
    assert acc.status == CriterionStatus.FAILED and acc.measured < 0.9
    assert rep.overall == "failed"


def test_all_specified_requirements_verified_gives_accepted(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=100, class_names=NAMES)
    _, bake = bakeoff_for(root, tmp_path / "o")
    spec = parse_with_rules("Detect scratches and rust. Need 90% accuracy, false rejection below 5%.")
    rep = evaluate_acceptance(spec, bake)
    assert rep.overall == "accepted" and rep.counts["unverified"] == 0
    assert "latency_ms" in rep.unspecified_targets


def test_no_ok_class_makes_false_reject_unverified(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=100, class_names=("scratch", "rust", "crack"))
    _, bake = bakeoff_for(root, tmp_path / "o")
    rep = evaluate_acceptance(parse_with_rules("Detect scratches. False rejection below 5%."), bake)
    frr = by_ref(rep, "max_false_reject_rate")[0]
    assert frr.status == CriterionStatus.UNVERIFIED and "no OK" in frr.reason


def test_small_test_set_is_unverified(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=20, class_names=NAMES)
    _, bake = bakeoff_for(root, tmp_path / "o")
    assert bake.test_metrics.n < 30
    rep = evaluate_acceptance(parse_with_rules("Detect scratches. Need 90% accuracy."), bake)
    assert by_ref(rep, "accuracy_target")[0].status == CriterionStatus.UNVERIFIED


def test_latency_reports_hardware_caveat(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=60, class_names=NAMES)
    _, bake = bakeoff_for(root, tmp_path / "o")
    rep = evaluate_acceptance(parse_with_rules("Detect rust. Under 500 ms on a Jetson."), bake)
    c = by_ref(rep, "latency_ms")[0]
    assert "NOT on the client's target hardware" in c.reason and "jetson" in c.reason


def test_wilson_interval_sane():
    lo, hi = wilson_interval(45, 45)
    assert 0.9 < lo < 1.0 and hi == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_markdown_mentions_unspecified_and_disclaimer(tmp_path):
    root = make_synthetic_dataset(tmp_path / "d", per_class=60, class_names=NAMES)
    _, bake = bakeoff_for(root, tmp_path / "o")
    rep = evaluate_acceptance(parse_with_rules("Detect scratches."), bake)
    md = render_acceptance_markdown(rep, bake)
    assert "Targets the client has not specified" in md and "do not guarantee" in md
